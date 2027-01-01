"""High-level wrapper around PIXIR's Byte-level BPE tokenizer artifact."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import tokenizers
from tokenizers import Tokenizer

from pixir.tokenizer.normalize import DEFAULT_NORM_FORM, NormForm, normalize_text


class PIXIRTokenizer:
    """Clean, validated wrapper around a trained HF ``tokenizers.Tokenizer``.

    Manages special token IDs (``<PAD>``, ``<BOS>``, ``<EOS>``, ``<UNK>``),
    truncation that preserves requested boundary tokens, right-padded batch
    encoding with attention masks, UTF-8-safe decoding, and atomic save/load
    of ``tokenizer.json`` + ``tokenizer_config.json``.
    """

    def __init__(
        self,
        backend: Tokenizer,
        *,
        pad_token: str = "<PAD>",
        bos_token: str = "<BOS>",
        eos_token: str = "<EOS>",
        unk_token: str = "<UNK>",
        norm_form: NormForm = DEFAULT_NORM_FORM,
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        if not isinstance(backend, Tokenizer):
            raise TypeError(f"Expected tokenizers.Tokenizer, got {type(backend).__name__}.")
        specials = (pad_token, bos_token, eos_token, unk_token)
        if any(not isinstance(tok, str) or not tok.strip() for tok in specials):
            raise ValueError("All special tokens must be non-empty strings.")
        if len(set(specials)) != len(specials):
            raise ValueError("All special tokens must be distinct.")
        if norm_form not in {"NFC", "NFKC"}:
            raise ValueError(f"Unsupported norm_form {norm_form!r}; expected 'NFC' or 'NFKC'.")

        resolved_ids: dict[str, int] = {}
        for tok in specials:
            tok_id = backend.token_to_id(tok)
            if tok_id is None:
                raise ValueError(f"Special token {tok!r} is missing from tokenizer vocabulary.")
            resolved_ids[tok] = int(tok_id)
        if len(set(resolved_ids.values())) != len(specials):
            raise ValueError(f"Special token IDs must be unique, got {resolved_ids}.")

        self._backend = backend
        self._pad_token = pad_token
        self._bos_token = bos_token
        self._eos_token = eos_token
        self._unk_token = unk_token
        self._norm_form: NormForm = norm_form
        self._special_ids = resolved_ids
        self._metadata: dict[str, Any] = dict(metadata) if metadata is not None else {}

    @property
    def backend(self) -> Tokenizer:
        """Underlying Hugging Face ``tokenizers.Tokenizer`` instance."""
        return self._backend

    @property
    def vocab_size(self) -> int:
        """Total vocabulary size including special tokens and byte alphabet."""
        return int(self._backend.get_vocab_size())

    @property
    def pad_token(self) -> str:
        return self._pad_token

    @property
    def bos_token(self) -> str:
        return self._bos_token

    @property
    def eos_token(self) -> str:
        return self._eos_token

    @property
    def unk_token(self) -> str:
        return self._unk_token

    @property
    def pad_token_id(self) -> int:
        return self._special_ids[self._pad_token]

    @property
    def bos_token_id(self) -> int:
        return self._special_ids[self._bos_token]

    @property
    def eos_token_id(self) -> int:
        return self._special_ids[self._eos_token]

    @property
    def unk_token_id(self) -> int:
        return self._special_ids[self._unk_token]

    @property
    def special_token_ids(self) -> dict[str, int]:
        """Copy of the mapping from special token string to integer ID."""
        return dict(self._special_ids)

    @property
    def norm_form(self) -> NormForm:
        return self._norm_form

    @property
    def metadata(self) -> dict[str, Any]:
        """Copy of stored artifact metadata (e.g. corpus provenance)."""
        return dict(self._metadata)

    def encode(
        self,
        text: str,
        *,
        add_bos: bool = False,
        add_eos: bool = False,
        max_length: int | None = None,
        truncate: bool = True,
        normalize: bool = False,
    ) -> list[int]:
        """Encode ``text`` into token IDs.

        By default ``normalize=False`` so lossless round-trip spacing and newlines
        are preserved (the backend's built-in ``NFC`` normalizer still runs).
        When ``max_length`` is set and ``truncate=True``, content tokens are
        truncated before wrapping with ``<BOS>`` / ``<EOS>`` so requested
        boundary tokens are preserved and ``len(ids) <= max_length``.
        """
        if not isinstance(text, str):
            raise TypeError(f"Expected str, got {type(text).__name__}.")
        if max_length is not None:
            if isinstance(max_length, bool) or not isinstance(max_length, int) or max_length < 1:
                raise ValueError(f"max_length must be a positive int, got {max_length!r}.")
            min_required = int(add_bos) + int(add_eos)
            if min_required > max_length:
                raise ValueError(
                    f"max_length={max_length} is too small for requested special tokens "
                    f"(requires at least {min_required})."
                )

        prepared = normalize_text(text, form=self._norm_form) if normalize else text
        ids: list[int] = list(self._backend.encode(prepared).ids) if prepared else []

        if max_length is not None:
            content_budget = max_length - int(add_bos) - int(add_eos)
            if len(ids) > content_budget:
                if not truncate:
                    total_len = len(ids) + int(add_bos) + int(add_eos)
                    raise ValueError(
                        f"Encoded length {total_len} exceeds max_length={max_length} "
                        f"with truncate=False."
                    )
                ids = ids[:content_budget]

        if add_bos:
            ids = [self.bos_token_id, *ids]
        if add_eos:
            ids = [*ids, self.eos_token_id]
        return ids

    def decode(
        self,
        token_ids: Sequence[int],
        *,
        skip_special_tokens: bool = True,
    ) -> str:
        """Decode a sequence of token IDs back into a UTF-8 string safely."""
        validated: list[int] = []
        v_size = self.vocab_size
        for raw_id in token_ids:
            if isinstance(raw_id, bool) or not isinstance(raw_id, int):
                raise ValueError(f"Token ID must be an int, got {type(raw_id).__name__}.")
            if not (0 <= raw_id < v_size):
                raise ValueError(
                    f"Token ID {raw_id} out of valid range [0, {v_size - 1}]."
                )
            validated.append(raw_id)

        if not validated:
            return ""
        return str(self._backend.decode(validated, skip_special_tokens=skip_special_tokens))

    def encode_batch(
        self,
        texts: Sequence[str],
        *,
        add_bos: bool = False,
        add_eos: bool = False,
        max_length: int | None = None,
        truncate: bool = True,
        pad: bool = True,
        pad_to_max_length: bool = False,
        normalize: bool = False,
    ) -> dict[str, list[list[int]]]:
        """Encode a batch of strings with optional right-padding and attention masks.

        Returns:
            Dictionary with:
            - ``input_ids``: list of token-ID lists.
            - ``attention_mask``: list of binary masks (``1`` real, ``0`` padding).
        """
        if isinstance(texts, (str, bytes)):
            raise TypeError("texts must be a sequence of str, not a single str/bytes.")
        if pad_to_max_length:
            if not pad:
                raise ValueError("pad_to_max_length=True requires pad=True.")
            if max_length is None:
                raise ValueError("pad_to_max_length=True requires max_length to be set.")

        if not texts:
            return {"input_ids": [], "attention_mask": []}

        encoded = [
            self.encode(
                text,
                add_bos=add_bos,
                add_eos=add_eos,
                max_length=max_length,
                truncate=truncate,
                normalize=normalize,
            )
            for text in texts
        ]

        if not pad:
            masks = [[1] * len(seq) for seq in encoded]
            return {"input_ids": encoded, "attention_mask": masks}

        target_len = max_length if pad_to_max_length else max(len(seq) for seq in encoded)
        assert target_len is not None
        padded_ids: list[list[int]] = []
        masks: list[list[int]] = []
        pad_id = self.pad_token_id
        for seq in encoded:
            pad_count = target_len - len(seq)
            padded_ids.append(seq + [pad_id] * pad_count)
            masks.append([1] * len(seq) + [0] * pad_count)
        return {"input_ids": padded_ids, "attention_mask": masks}

    def save(self, output_dir: str | Path) -> dict[str, str]:
        """Atomically save ``tokenizer.json`` and ``tokenizer_config.json``."""
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        tok_path = out_dir / "tokenizer.json"
        tok_tmp = out_dir / "tokenizer.json.tmp"
        self._backend.save(str(tok_tmp))
        tok_tmp.replace(tok_path)

        config_payload: dict[str, Any] = dict(self._metadata)
        config_payload.update(
            {
                "name": config_payload.get("name", "pixir-bpe"),
                "type": config_payload.get("type", "byte_level_bpe"),
                "vocab_size": self.vocab_size,
                "norm_form": self._norm_form,
                "pad_token": self._pad_token,
                "bos_token": self._bos_token,
                "eos_token": self._eos_token,
                "unk_token": self._unk_token,
                "special_token_ids": self.special_token_ids,
                "tokenizers_version": tokenizers.__version__,
            }
        )

        cfg_path = out_dir / "tokenizer_config.json"
        cfg_tmp = out_dir / "tokenizer_config.json.tmp"
        cfg_tmp.write_text(
            json.dumps(config_payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        cfg_tmp.replace(cfg_path)

        return {
            "tokenizer_json": str(tok_path),
            "tokenizer_config_json": str(cfg_path),
        }

    @classmethod
    def load(cls, tokenizer_dir: str | Path) -> PIXIRTokenizer:
        """Load and validate a saved tokenizer directory."""
        directory = Path(tokenizer_dir)
        tok_path = directory / "tokenizer.json"
        cfg_path = directory / "tokenizer_config.json"
        if not tok_path.is_file():
            raise FileNotFoundError(f"Missing tokenizer artifact: {tok_path}")
        if not cfg_path.is_file():
            raise FileNotFoundError(f"Missing tokenizer config: {cfg_path}")

        meta = json.loads(cfg_path.read_text(encoding="utf-8"))
        if not isinstance(meta, Mapping):
            raise ValueError(f"tokenizer_config.json in {directory} must be a JSON object.")

        backend = Tokenizer.from_file(str(tok_path))
        expected_vocab = meta.get("vocab_size")
        if expected_vocab is not None and int(expected_vocab) != int(backend.get_vocab_size()):
            raise ValueError(
                f"Vocab size mismatch in {directory}: config={expected_vocab}, "
                f"tokenizer.json={backend.get_vocab_size()}."
            )

        norm_form = meta.get("norm_form", DEFAULT_NORM_FORM)
        instance = cls(
            backend,
            pad_token=meta.get("pad_token", "<PAD>"),
            bos_token=meta.get("bos_token", "<BOS>"),
            eos_token=meta.get("eos_token", "<EOS>"),
            unk_token=meta.get("unk_token", "<UNK>"),
            norm_form=norm_form,
            metadata=meta,
        )

        expected_specials = meta.get("special_token_ids")
        if isinstance(expected_specials, Mapping):
            for tok, exp_id in expected_specials.items():
                actual_id = instance._special_ids.get(tok)
                if actual_id != exp_id:
                    raise ValueError(
                        f"Special token ID mismatch for {tok!r}: "
                        f"config={exp_id}, tokenizer.json={actual_id}."
                    )
        return instance
