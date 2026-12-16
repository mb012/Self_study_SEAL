import math
import random

import torch
import transformers
from tqdm import tqdm


class Trainer:
    def __init__(self, train_cfg):
        self.batch_size = train_cfg.batch_size
        self.warmup_steps = train_cfg.warmup_steps
        self.weight_decay = train_cfg.weight_decay
        self.max_steps = train_cfg.max_steps
        self.log_loss = train_cfg.log_loss
        self.max_grad_norm = train_cfg.max_grad_norm
        self.lr_scheduler = train_cfg.lr_scheduler
        # the authors pad every document to a fixed length with EOS and keep the padding in the loss
        self.pad_to_length = None
        self.pad_token_id = None

    def pad(self, input_ids, labels):
        input_ids = input_ids[:, :self.pad_to_length]
        labels = labels[:, :self.pad_to_length]
        n_pad = self.pad_to_length - input_ids.shape[-1]
        padding = torch.full((1, n_pad), self.pad_token_id, dtype=input_ids.dtype)
        attention_mask = torch.cat([torch.ones_like(input_ids), torch.zeros_like(padding)], dim=-1)
        return torch.cat([input_ids, padding], dim=-1), torch.cat([labels, padding], dim=-1), attention_mask

    def train(self, model, inputs, labels, lr, n_epochs):
        steps_per_epoch = math.ceil(len(inputs) / self.batch_size)
        trainable_params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=self.weight_decay)
        scheduler = transformers.get_scheduler(
            self.lr_scheduler, optimizer, num_warmup_steps=self.warmup_steps,
            num_training_steps=steps_per_epoch * n_epochs,
        )
        if self.max_steps is not None and n_epochs * len(inputs) // self.batch_size > self.max_steps:
            n_epochs = 0

        model.train()
        indices = list(range(len(inputs)))
        for epoch in tqdm(range(n_epochs), disable=not self.log_loss):
            random.shuffle(indices)
            total_loss = 0.0
            for start in range(0, len(indices), self.batch_size):
                batch = indices[start:start + self.batch_size]
                for i in batch:
                    input_ids, label_ids, attention_mask = inputs[i], labels[i], None
                    if self.pad_to_length is not None:
                        input_ids, label_ids, attention_mask = self.pad(input_ids, label_ids)
                        attention_mask = attention_mask.to(model.device)
                    output = model(input_ids.to(model.device), attention_mask=attention_mask,
                                   labels=label_ids.to(model.device))
                    # accumulate gradients
                    loss = output["loss"] / len(batch)
                    if self.log_loss:
                        total_loss += loss.item()
                    loss.backward()
                if self.max_grad_norm is not None:
                    torch.nn.utils.clip_grad_norm_(trainable_params, self.max_grad_norm)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            if self.log_loss:
                print("loss:", total_loss / steps_per_epoch)
