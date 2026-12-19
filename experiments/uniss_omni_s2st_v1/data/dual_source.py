"""Join the speech manifests to the BiCodec targets in the local parquets.

Two sources, because neither alone is enough:

  - the manifest carries the source audio (as a ``wds://`` byte range), the
    transcript and the translation, but its ``target_codec_codes`` come from
    the Qwen3-TTS-Tokenizer at 12 Hz, which is not this project's codec;
  - the local ``data/raw/UniST/*.parquet`` carry ``target_bicodec`` and the
    32-token ``bicodec_global``, which are.

``provenance`` links them by ``source_parquet`` and ``source_row_index``. The
32 global tokens bypass the language model entirely and are where this
project's AutoPCP result comes from, which is the reason for taking the
parquet route rather than the manifest's own codec.

Only a subset of each manifest's shards was fetched, so records whose tar is
not present locally are skipped rather than treated as an error.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
import pyarrow.parquet as pq

from experiments.uniss_omni_s2st_v1.data.wds_resolver import (
    WdsRef,
    available_shards,
    parse_wds_uri,
    read_audio,
)

PARQUET_COLUMNS = ["id", "transcription", "translation", "target_bicodec", "bicodec_global"]


class JoinIntegrityError(ValueError):
    """The parquet row does not describe the same utterance as the manifest."""


@dataclass(frozen=True)
class Utterance:
    record_id: str
    sample_id: str
    source_lang: str
    target_lang: str
    source_transcript: str
    target_text: str
    audio_ref: WdsRef
    parquet_name: str
    row_index: int
    target_bicodec: np.ndarray
    bicodec_global: np.ndarray

    def waveform(self, audio_root: str | Path) -> tuple[np.ndarray, int]:
        return read_audio(self.audio_ref, audio_root)


class ParquetColumnCache:
    """Hold one parquet's joined columns at a time.

    The index walks a manifest in order and a manifest is a single shard, so
    one resident file is enough; holding several would cost hundreds of MB
    for no gain.
    """

    def __init__(self, parquet_root: str | Path):
        self.parquet_root = Path(parquet_root)
        self._name: str | None = None
        self._table = None

    def row(self, parquet_name: str, row_index: int) -> dict:
        if parquet_name != self._name:
            self._table = pq.read_table(
                self.parquet_root / parquet_name, columns=PARQUET_COLUMNS
            )
            self._name = parquet_name
        if not 0 <= row_index < self._table.num_rows:
            raise JoinIntegrityError(
                f"{parquet_name}: row {row_index} outside 0..{self._table.num_rows}"
            )
        return {name: self._table[name][row_index].as_py() for name in PARQUET_COLUMNS}


def iter_utterances(
    manifest: str | Path,
    *,
    audio_root: str | Path,
    parquet_root: str | Path,
    limit: int = 0,
    shards: set[str] | None = None,
    task: str = "speech_to_speech_translation",
    require_audio: bool = True,
) -> Iterator[Utterance]:
    """Yield manifest records, by default only those whose audio is local.

    ``require_audio=False`` drops the locality filter. The TTS warmup reads
    target text and target codes only -- the source waveform never enters
    it -- so restricting that stage to the shards whose tars were fetched
    would discard most of the manifests for no reason. Calling
    ``Utterance.waveform`` on such a record will still fail, which is
    correct: it means a stage that does need audio asked for one that is
    not here.
    """
    present = (
        None
        if not require_audio
        else (available_shards(audio_root) if shards is None else shards)
    )
    cache = ParquetColumnCache(parquet_root)
    produced = 0

    with Path(manifest).open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            if task and record.get("task") != task:
                continue
            audios = record.get("audios") or []
            if not audios:
                continue
            ref = parse_wds_uri(audios[0])
            if present is not None and ref.shard not in present:
                continue

            provenance = record.get("provenance") or {}
            row = cache.row(
                provenance["source_parquet"], int(provenance["source_row_index"])
            )
            # The join is by row index, so a parquet reordered or regenerated
            # upstream would silently pair audio with someone else's codes.
            # The id is the check that this has not happened.
            if row["id"] != record["id"]:
                raise JoinIntegrityError(
                    f"{provenance['source_parquet']} row"
                    f" {provenance['source_row_index']}: id {row['id']!r}"
                    f" but manifest says {record['id']!r}"
                )
            target_bicodec = np.asarray(row["target_bicodec"], dtype=np.int64)
            expected = provenance.get("target_bicodec_len")
            if expected is not None and len(target_bicodec) != int(expected):
                raise JoinIntegrityError(
                    f"{record['id']}: target_bicodec is {len(target_bicodec)}"
                    f" but provenance says {expected}"
                )

            yield Utterance(
                record_id=record["record_id"],
                sample_id=record["id"],
                source_lang=record["source_lang"],
                target_lang=record["target_lang"],
                source_transcript=record.get("source_transcript") or "",
                target_text=record.get("target_text") or "",
                audio_ref=ref,
                parquet_name=provenance["source_parquet"],
                row_index=int(provenance["source_row_index"]),
                target_bicodec=target_bicodec,
                bicodec_global=np.asarray(row["bicodec_global"], dtype=np.int64),
            )
            produced += 1
            if limit and produced >= limit:
                return
