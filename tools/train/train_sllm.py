# Copyright (c) 2024, School of Artificial Intelligence, OPtics and ElectroNics(iOPEN),
# Northwestern PolyTechnical University,
# and Institute of Artificial Intelligence (TeleAI), China Telecom.
#
# Author:   Coder.AN (an.hongjun@foxmail.com)
#           Huasen Chen (chenyifan1@mail.nwpu.edu.cn)
#
#
# This software is licensed under the MIT License.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.

import os
import argparse

import torch
from dataclasses import dataclass, field
from torch.utils.data import DataLoader, SequentialSampler, DistributedSampler
from torch.optim import AdamW
from torch.optim.lr_scheduler import LinearLR, CosineAnnealingLR, SequentialLR
from transformers import Trainer, TrainingArguments

from sentence_vae.utils import get_config, get_tokenizer, get_dtype, load_yaml
from sentence_vae.models import SentenceLLM
from sentence_vae.data import TeleDSDataset, PassageCollate, SLLM_PPL

torch.multiprocessing.set_sharing_strategy("file_system")


def init_dist(launcher):
    if launcher == "none":
        return
    if torch.distributed.is_available() and not torch.distributed.is_initialized():
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        torch.distributed.init_process_group(backend=backend, init_method="env://")


@dataclass
class SentenceTrainingArguments(TrainingArguments):
    cosine_tmax: int = field(default=0, metadata={"help": "CosineAnnealingLR T_max."})
    resume_train: bool = field(
        default=False,
        metadata={"help": "Resume from the last checkpoint if available."},
    )


class SentenceTrainer(Trainer):
    def __init__(self, eval_metric_cls, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.eval_metric_cls = eval_metric_cls

    def get_train_dataloader(self):
        if self.train_dataset is None:
            return None
        train_dataset = self.train_dataset
        if self.args.world_size > 1:
            sampler = DistributedSampler(train_dataset, shuffle=False)
        else:
            sampler = SequentialSampler(train_dataset)
        return DataLoader(
            train_dataset,
            batch_size=self.args.train_batch_size,
            sampler=sampler,
            collate_fn=self.data_collator,
            num_workers=self.args.dataloader_num_workers,
            prefetch_factor=self.args.dataloader_prefetch_factor,
            pin_memory=self.args.dataloader_pin_memory,
        )

    def get_eval_dataloader(self, eval_dataset=None):
        eval_dataset = eval_dataset if eval_dataset is not None else self.eval_dataset
        if eval_dataset is None:
            return None
        if self.args.world_size > 1:
            sampler = DistributedSampler(eval_dataset, shuffle=False)
        else:
            sampler = SequentialSampler(eval_dataset)
        return DataLoader(
            eval_dataset,
            batch_size=self.args.eval_batch_size,
            sampler=sampler,
            collate_fn=self.data_collator,
            num_workers=self.args.dataloader_num_workers,
            prefetch_factor=self.args.dataloader_prefetch_factor,
            pin_memory=self.args.dataloader_pin_memory,
        )

    def compute_loss(
        self, model, inputs, return_outputs=False, *, num_items_in_batch=None
    ):
        outputs = model(**inputs, mode="loss")
        if isinstance(outputs, dict):
            losses = [value for value in outputs.values() if torch.is_tensor(value)]
            loss = sum(losses) if losses else None
        else:
            loss = outputs
        return (loss, outputs) if return_outputs else loss

    def create_optimizer_and_scheduler(self, num_training_steps):
        if self.model is None:
            raise ValueError("Trainer requires a model to be set.")
        self.optimizer = AdamW(
            self.model.parameters(),
            lr=self.args.learning_rate,
            weight_decay=self.args.weight_decay,
        )
        warmup_iters = self.args.warmup_steps
        schedulers = []
        milestones = []
        if warmup_iters > 0:
            schedulers.append(
                LinearLR(self.optimizer, start_factor=1e-3, total_iters=warmup_iters)
            )
            milestones.append(warmup_iters)
        cosine_tmax = max(self.args.cosine_tmax, 1)
        schedulers.append(CosineAnnealingLR(self.optimizer, T_max=cosine_tmax))
        if len(schedulers) == 1:
            self.lr_scheduler = schedulers[0]
        else:
            self.lr_scheduler = SequentialLR(
                self.optimizer, schedulers, milestones=milestones
            )

    def evaluate(self, eval_dataset=None, ignore_keys=None, metric_key_prefix="eval"):
        eval_dataset = eval_dataset if eval_dataset is not None else self.eval_dataset
        if eval_dataset is None:
            return {}
        dataloader = self.get_eval_dataloader(eval_dataset)
        metric = self.eval_metric_cls()
        self.model.eval()
        for batch in dataloader:
            batch = self._prepare_inputs(batch)
            with torch.no_grad():
                outputs = self.model(**batch, mode="predict")
            metric.process(batch, outputs)
        metrics = metric.compute_metrics(metric.results)
        self.log(metrics)
        return metrics


def make_parser():
    parser = argparse.ArgumentParser("SentenceLLM train parser.")
    parser.add_argument("-c", "--config", type=str, required=True)
    parser.add_argument("--local-rank", "--local_rank", type=int, default=0)
    parser.add_argument(
        "--launcher",
        choices=["none", "pytorch", "slurm", "mpi"],
        default="none",
        help="job launcher",
    )
    parser.add_argument("--teleds_ip", type=str, default="127.0.0.1")
    parser.add_argument("--teleds_port", type=int, default=8001)
    return parser


def main(args):
    cfg = load_yaml(args.config)
    expn = os.path.splitext(os.path.basename(args.config))[0]
    svae_ref_model_cfg = get_config(cfg["svae"]["ref_model_dir"])

    if args.launcher != "none":
        init_dist(args.launcher)

    model = SentenceLLM(
        svae_hidden_size=svae_ref_model_cfg.hidden_size,
        svae_vocab_size=svae_ref_model_cfg.vocab_size,
        svae_learnable_add=cfg["svae"]["learnable_add"],
        svae_load_ref_model=cfg["svae"]["load_ref_model"],
        svae_ref_model_dir=cfg["svae"]["ref_model_dir"],
        svae_ref_model_dtype=svae_ref_model_cfg.torch_dtype,
        svae_finetune_embedding=cfg["svae"]["finetune_embedding"],
        svae_word_embed_proj_dim=svae_ref_model_cfg.word_embed_proj_dim,
        svae_num_attention_heads=svae_ref_model_cfg.num_attention_heads,
        svae_num_hidden_layers=cfg["svae"]["num_hidden_layers"],
        svae_model_path=cfg["svae"]["model_path"],
        llm_ref_model_dir=cfg["llm"]["ref_model_dir"],
        llm_ref_model_dtype=svae_ref_model_cfg.torch_dtype,
        llm_finetune_layers=cfg["llm"]["finetune_layers"],
        finetune_svae=cfg["finetune_svae"],
        max_sentence_len=cfg["max_sen_len"],
        max_sentence_num=cfg["max_sen_num"],
        dropout=svae_ref_model_cfg.dropout,
        bos_id=svae_ref_model_cfg.bos_token_id,
        pad_id=svae_ref_model_cfg.pad_token_id,
        end_id=svae_ref_model_cfg.eos_token_id,
        device=torch.device(cfg["device"]),
        dtype=get_dtype(cfg["dtype"]),
    )

    tokenizer = get_tokenizer(
        ckpt_path=cfg["svae"]["ref_model_dir"], max_seq_len=cfg["max_sen_len"]
    )

    train_dataset = TeleDSDataset(
        server_ip=args.teleds_ip, server_port=args.teleds_port
    )
    eval_dataset = TeleDSDataset(
        server_ip=args.teleds_ip, server_port=args.teleds_port, eval_mode=True
    )

    collate_fn = PassageCollate(
        tokenizer=tokenizer,
        max_sentence_len=cfg["max_sen_len"],
        max_sentence_num=cfg["max_sen_num"],
        padding=True,
    )

    def collate_to_dict(batch):
        sentence_mask, sentence_toks, tok_mask = collate_fn(batch)
        return {
            "sentence_mask": sentence_mask,
            "sentence_toks": sentence_toks,
            "tok_mask": tok_mask,
        }

    learning_rate = cfg["batch_size"] * cfg["base_lr"]
    output_dir = f"exp/SentenceVAE-{expn}"
    training_args_kwargs = dict(
        output_dir=output_dir,
        per_device_train_batch_size=cfg["batch_size"],
        per_device_eval_batch_size=cfg["batch_size"],
        learning_rate=learning_rate,
        weight_decay=0.01,
        max_steps=cfg["max_iters"],
        warmup_steps=cfg["warmup_iters"],
        eval_steps=cfg["val_iters"],
        save_steps=cfg["save_checkpoint_iters"],
        save_total_limit=cfg["max_keep_ckpts"],
        save_strategy="steps",
        logging_steps=cfg["val_iters"],
        remove_unused_columns=False,
        report_to=["tensorboard"],
        fp16=cfg["dtype"] in ["fp16", "float16"],
        bf16=cfg["dtype"] in ["bf16", "bfloat16"],
        dataloader_num_workers=cfg["dataloader_num_workers"],
        dataloader_prefetch_factor=cfg["dataloader_prefetch_factor"],
        load_best_model_at_end=True,
        metric_for_best_model="eval_ppl",
        greater_is_better=False,
        max_grad_norm=1.0,
        cosine_tmax=cfg["cosineannealinglr_tmax"],
        resume_train=cfg["resume_train"],
    )
    if "eval_strategy" in SentenceTrainingArguments.__dataclass_fields__:
        training_args_kwargs["eval_strategy"] = "steps"
    else:
        training_args_kwargs["evaluation_strategy"] = "steps"
    training_args = SentenceTrainingArguments(**training_args_kwargs)

    trainer = SentenceTrainer(
        eval_metric_cls=SLLM_PPL,
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=collate_to_dict,
        tokenizer=tokenizer,
    )

    resume_checkpoint = None
    if training_args.resume_train:
        from transformers.trainer_utils import get_last_checkpoint

        resume_checkpoint = get_last_checkpoint(output_dir)

    trainer.train(resume_from_checkpoint=resume_checkpoint)


if __name__ == "__main__":
    args = make_parser().parse_args()
    main(args)
