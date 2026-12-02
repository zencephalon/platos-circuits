"""Sequential Hugging Face LM wrapper for extraction, patching, and evaluation."""

from __future__ import annotations

import gc
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer


class LM:
    """Memory-friendly wrapper around a single causal LM checkpoint.

    Designed for sequential loading on Colab A100/L4: load Model A, extract states,
    call .free(), then load Model B.
    """

    def __init__(
        self,
        model_id_or_path: str,
        name: Optional[str] = None,
        sink_mode: str = "nl_bos",
        dtype: torch.dtype = torch.bfloat16,
        device: Optional[str] = None,
        attn_implementation: str = "sdpa",
    ) -> None:
        self.model_id = model_id_or_path
        self.name = name or model_id_or_path.split("/")[-1]
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

        self.tok = AutoTokenizer.from_pretrained(model_id_or_path, use_fast=True)
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.tok.padding_side = "right"

        self.has_auto_bos = len(self.tok.encode("Hello", add_special_tokens=True)) > len(
            self.tok.encode("Hello", add_special_tokens=False)
        )
        self.set_sink_mode(sink_mode)

        load_dtype = dtype if self.device.type == "cuda" else torch.float32
        ver_parts = [int(p) for p in transformers.__version__.split(".")[:2] if p.isdigit()]
        dtype_kw = "dtype" if tuple(ver_parts) >= (4, 56) else "torch_dtype"
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id_or_path,
            **{dtype_kw: load_dtype},
            attn_implementation=attn_implementation if self.device.type == "cuda" else "eager",
        ).eval().to(self.device)
        self.blocks = self.model.model.layers
        self.n_layers = len(self.blocks)
        self.d_model = int(self.model.config.hidden_size)
        self.d_ff = int(self.blocks[0].mlp.down_proj.in_features)
        self.d_attn_in = int(self.blocks[0].self_attn.o_proj.in_features)

    def free(self) -> None:
        """Release model weights from GPU VRAM."""
        if hasattr(self, "blocks"):
            self.blocks = None
        if hasattr(self, "model") and self.model is not None:
            del self.model
            self.model = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def set_sink_mode(self, sink_mode: str) -> None:
        self.sink_mode = sink_mode
        if self.has_auto_bos or sink_mode == "no_bos":
            self.sink_prefix = ""
        elif sink_mode == "eot_bos":
            self.sink_prefix = self.tok.bos_token or self.tok.eos_token or ""
        elif sink_mode == "nl_bos":
            self.sink_prefix = "\n"
        else:
            raise ValueError(f"Unknown sink_mode={sink_mode!r}")

    def full_text(self, text: str) -> str:
        return self.sink_prefix + text

    def answer_token_id(self, text: str, answer: str, prepend_space: bool = False) -> int:
        """Return single token ID for `answer` immediately following `text`, or -1 if multi-token."""
        txt = self.full_text(text)
        suffix = (" " + answer) if prepend_space else answer
        prefix = self.tok.encode(txt, add_special_tokens=True)
        full = self.tok.encode(txt + suffix, add_special_tokens=True)
        if len(full) == len(prefix) + 1 and full[:-1] == prefix:
            return int(full[-1])
        return -1

    def char_span_to_token_span(
        self,
        offsets: torch.Tensor,
        char_start: int,
        char_end: int,
    ) -> Tuple[int, int]:
        """Map a raw character span (before sink_prefix) to inclusive token indices (t_start, t_end)."""
        s0 = len(self.sink_prefix) + char_start
        s1 = len(self.sink_prefix) + char_end
        ov = ((offsets[:, 1] > s0) & (offsets[:, 0] < s1) & (offsets[:, 1] > offsets[:, 0])).nonzero()
        if len(ov) >= 1:
            return int(ov[0].item()), int(ov[-1].item())
        hits = ((offsets[:, 0] < s1) & (offsets[:, 1] >= s1)).nonzero()
        pos = int(hits[0].item()) if len(hits) >= 1 else int((offsets[:, 1] <= s1).nonzero()[-1].item())
        return pos, pos

    def _resolve_positions(
        self,
        enc: Dict[str, torch.Tensor],
        offsets: Optional[torch.Tensor],
        char_spans: Optional[Sequence[Tuple[int, int]]],
        positions: Optional[Sequence[int]],
    ) -> torch.Tensor:
        if positions is not None:
            return torch.tensor(positions, device=self.device, dtype=torch.long)
        if char_spans is not None and offsets is not None:
            pos_list = [
                self.char_span_to_token_span(off, s0, s1)[1]
                for (s0, s1), off in zip(char_spans, offsets)
            ]
            return torch.tensor(pos_list, device=self.device, dtype=torch.long)
        return (enc["attention_mask"].sum(dim=1) - 1).to(self.device)

    @torch.inference_mode()
    def eval_next_token(
        self,
        texts: Sequence[str],
        target_ids: Sequence[int],
        batch_size: int = 32,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Evaluate next-token prediction accuracy and rank for each prompt.

        Returns:
            (top1_hits [N] bool, target_ranks [N] int64 1-indexed, top1_ids [N] int64)
        """
        n = len(texts)
        targets = np.asarray(target_ids, dtype=np.int64)
        if n == 0:
            return np.zeros(0, dtype=bool), np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)

        top1 = np.zeros(n, dtype=np.int64)
        ranks = np.zeros(n, dtype=np.int64)
        for st in range(0, n, batch_size):
            batch = texts[st : st + batch_size]
            bsz = len(batch)
            enc = self.tok([self.full_text(t) for t in batch], padding=True, return_tensors="pt").to(
                self.device
            )
            rows_t = torch.arange(bsz, device=self.device)
            last_t = enc["attention_mask"].sum(dim=1) - 1
            h = self.model.model(**enc, use_cache=False).last_hidden_state
            logits = self.model.lm_head(h[rows_t, last_t]).float()
            top1[st : st + bsz] = logits.argmax(dim=-1).cpu().numpy()

            tgt_t = torch.tensor(targets[st : st + bsz], device=self.device, dtype=torch.long)
            tgt_scores = logits[rows_t, tgt_t].unsqueeze(1)
            batch_ranks = (logits > tgt_scores).sum(dim=-1) + 1
            ranks[st : st + bsz] = batch_ranks.cpu().numpy()

        hits = top1 == targets
        return hits, ranks, top1

    @torch.inference_mode()
    def extract_hidden_states(
        self,
        texts: Sequence[str],
        layers: Optional[Sequence[int]] = None,
        char_spans: Optional[Sequence[Tuple[int, int]]] = None,
        positions: Optional[Sequence[int]] = None,
        batch_size: int = 16,
    ) -> torch.Tensor:
        """Extract post-block residual states [N, len(layers), d_model] in float32 on CPU."""
        sel_layers = list(range(self.n_layers)) if layers is None else [int(l) for l in layers]
        n = len(texts)
        out = torch.empty((n, len(sel_layers), self.d_model), dtype=torch.float32)

        for st in range(0, n, batch_size):
            batch = texts[st : st + batch_size]
            bsz = len(batch)
            need_offsets = char_spans is not None
            enc = self.tok(
                [self.full_text(t) for t in batch],
                padding=True,
                return_offsets_mapping=need_offsets,
                return_tensors="pt",
            )
            offsets = enc.pop("offset_mapping") if need_offsets else None
            batch_spans = char_spans[st : st + bsz] if char_spans is not None else None
            batch_pos = positions[st : st + bsz] if positions is not None else None
            enc = {k: v.to(self.device) for k, v in enc.items()}
            pos_t = self._resolve_positions(enc, offsets, batch_spans, batch_pos)
            rows_t = torch.arange(bsz, device=self.device)

            handles = []

            def make_hook(slot_idx: int):
                def hook(_mod, _inp, output):
                    h = output[0] if isinstance(output, tuple) else output
                    out[st : st + bsz, slot_idx] = h[rows_t, pos_t].float().cpu()

                return hook

            try:
                for slot_idx, l_idx in enumerate(sel_layers):
                    handles.append(self.blocks[l_idx].register_forward_hook(make_hook(slot_idx)))
                self.model.model(**enc, use_cache=False)
            finally:
                for hd in handles:
                    hd.remove()

        return out

    @torch.inference_mode()
    def extract_layer_keys_and_resid(
        self,
        texts: Sequence[str],
        layer_idx: int,
        target: str = "mlp",
        char_spans: Optional[Sequence[Tuple[int, int]]] = None,
        positions: Optional[Sequence[int]] = None,
        batch_size: int = 16,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Extract input keys to down_proj ('mlp') or o_proj ('attn') plus post-block residual state."""
        n = len(texts)
        d_in = self.d_ff if target == "mlp" else self.d_attn_in
        K = torch.empty((n, d_in), dtype=torch.float32)
        H = torch.empty((n, self.d_model), dtype=torch.float32)
        mod = (
            self.blocks[layer_idx].mlp.down_proj
            if target == "mlp"
            else self.blocks[layer_idx].self_attn.o_proj
        )

        for st in range(0, n, batch_size):
            batch = texts[st : st + batch_size]
            bsz = len(batch)
            need_offsets = char_spans is not None
            enc = self.tok(
                [self.full_text(t) for t in batch],
                padding=True,
                return_offsets_mapping=need_offsets,
                return_tensors="pt",
            )
            offsets = enc.pop("offset_mapping") if need_offsets else None
            batch_spans = char_spans[st : st + bsz] if char_spans is not None else None
            batch_pos = positions[st : st + bsz] if positions is not None else None
            enc = {k: v.to(self.device) for k, v in enc.items()}
            pos_t = self._resolve_positions(enc, offsets, batch_spans, batch_pos)
            rows_t = torch.arange(bsz, device=self.device)

            handles = []

            def pre(_m, inp):
                K[st : st + bsz] = inp[0][rows_t, pos_t].float().cpu()

            def post(_m, _inp, output):
                h = output[0] if isinstance(output, tuple) else output
                H[st : st + bsz] = h[rows_t, pos_t].float().cpu()

            try:
                handles.append(mod.register_forward_pre_hook(pre))
                handles.append(self.blocks[layer_idx].register_forward_hook(post))
                self.model.model(**enc, use_cache=False)
            finally:
                for hd in handles:
                    hd.remove()

        return K, H

    @torch.inference_mode()
    def eval_patched(
        self,
        texts: Sequence[str],
        target_ids: Sequence[int],
        layer_ops: Dict[int, torch.Tensor],
        char_spans: Optional[Sequence[Tuple[int, int]]] = None,
        positions: Optional[Sequence[int]] = None,
        mask_char_spans: Optional[Sequence[Tuple[int, int]]] = None,
        mask_subject_prefix: bool = False,
        allow_mask_pos0: bool = False,
        batch_size: int = 16,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Evaluate next-token accuracy with multi-layer residual patching and optional KV masking.

        Returns:
            (hits [N] bool, top1_ids [N] int64)
        """
        n = len(texts)
        targets = np.asarray(target_ids, dtype=np.int64)
        top1 = np.zeros(n, dtype=np.int64)

        for st in range(0, n, batch_size):
            batch = texts[st : st + batch_size]
            bsz = len(batch)
            need_offsets = (char_spans is not None) or (mask_char_spans is not None)
            enc = self.tok(
                [self.full_text(t) for t in batch],
                padding=True,
                return_offsets_mapping=need_offsets,
                return_tensors="pt",
            )
            offsets = enc.pop("offset_mapping") if need_offsets else None
            batch_spans = char_spans[st : st + bsz] if char_spans is not None else None
            batch_pos = positions[st : st + bsz] if positions is not None else None
            enc = {k: v.to(self.device) for k, v in enc.items()}

            pos_t = self._resolve_positions(enc, offsets, batch_spans, batch_pos)
            rows_t = torch.arange(bsz, device=self.device)
            last_t = enc["attention_mask"].sum(dim=1) - 1
            seq_len = int(enc["input_ids"].shape[1])
            position_ids = (
                torch.arange(seq_len, device=self.device, dtype=torch.long)
                .unsqueeze(0)
                .expand(bsz, seq_len)
            )

            attn_mask = enc["attention_mask"].clone()
            if mask_subject_prefix and batch_spans is not None and offsets is not None:
                for j, ((c0, c1), off) in enumerate(zip(batch_spans, offsets)):
                    t0, t1 = self.char_span_to_token_span(off, c0, c1)
                    m0 = t0 if allow_mask_pos0 else max(1, t0)
                    if t1 > m0:
                        attn_mask[j, m0:t1] = 0
            if mask_char_spans is not None and offsets is not None:
                batch_masks = mask_char_spans[st : st + bsz]
                for j, ((c0, c1), off) in enumerate(zip(batch_masks, offsets)):
                    t0, t1 = self.char_span_to_token_span(off, c0, c1)
                    m0 = t0 if allow_mask_pos0 else max(1, t0)
                    # Mask inclusive token span, protecting the patched position itself
                    p_cur = int(pos_t[j].item())
                    for tok_i in range(m0, t1 + 1):
                        if tok_i != p_cur:
                            attn_mask[j, tok_i] = 0

            handles = []

            def make_hook(payload: torch.Tensor):
                def apply(_mod, _inp, output):
                    is_tup = isinstance(output, tuple)
                    h = (output[0] if is_tup else output).clone()
                    h[rows_t, pos_t] = payload[st : st + bsz].to(device=h.device, dtype=h.dtype)
                    return (h,) + output[1:] if is_tup else h

                return apply

            try:
                for l_idx, payload in layer_ops.items():
                    handles.append(self.blocks[l_idx].register_forward_hook(make_hook(payload)))
                out = self.model.model(
                    input_ids=enc["input_ids"],
                    attention_mask=attn_mask,
                    position_ids=position_ids,
                    use_cache=False,
                ).last_hidden_state
                logits = self.model.lm_head(out[rows_t, last_t]).float()
                top1[st : st + bsz] = logits.argmax(dim=-1).cpu().numpy()
            finally:
                for hd in handles:
                    hd.remove()

        return top1 == targets, top1

    @torch.inference_mode()
    def generate_completions(
        self,
        prompts: Sequence[str],
        max_new_tokens: int = 128,
        seed: int = 42,
        temperature: float = 0.0,
        batch_size: int = 8,
    ) -> List[str]:
        """Generate completions with fixed seed for paired before/after behavioral evaluation."""
        orig_side = self.tok.padding_side
        self.tok.padding_side = "left"
        outputs: List[str] = []
        try:
            for st in range(0, len(prompts), batch_size):
                batch = prompts[st : st + batch_size]
                enc = self.tok([self.full_text(p) for p in batch], padding=True, return_tensors="pt").to(
                    self.device
                )
                torch.manual_seed(seed + st)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(seed + st)
                gen_kwargs = {
                    "max_new_tokens": max_new_tokens,
                    "pad_token_id": self.tok.pad_token_id,
                    "do_sample": temperature > 0.0,
                }
                if temperature > 0.0:
                    gen_kwargs["temperature"] = temperature
                    gen_kwargs["top_p"] = 0.95
                gen = self.model.generate(**enc, **gen_kwargs)
                in_len = enc["input_ids"].shape[1]
                for row in gen:
                    outputs.append(self.tok.decode(row[in_len:], skip_special_tokens=True))
        finally:
            self.tok.padding_side = orig_side
        return outputs
