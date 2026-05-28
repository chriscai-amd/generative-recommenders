# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0

# pyre-unsafe
"""
Yambda dataset for the DLRMv3 HSTU `modules/` path.

Reads the same parquets produced by Primus-DLRM's preprocessing (no runtime
dep on Primus). Each sample is one anchor LISTEN event with:
  * label = (played_ratio >= LISTEN_PLUS_THRESHOLD) — the listen_plus bit
  * a chronologically interleaved 3-pool history (listen+/like/skip), with
    pool identity tagged per-position in `action_weight` (bits 1/2/4)
  * 7 pre-hashed cross-feature ids exposed as length-1 contextual entries

Hash formula is byte-identical to `primus_dlrm.data.hashing.cross_hash_nway`
so embedding rows are interchangeable.
"""

import logging
import os
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import polars as pl
import torch
from generative_recommenders.dlrm_v3.datasets.dataset import DLRMv3RandomDataset
from generative_recommenders.dlrm_v3.datasets.utils import xxhash_cross
from generative_recommenders.modules.dlrm_hstu import DlrmHSTUConfig
from torchrec.sparse.jagged_tensor import KeyedJaggedTensor

logger = logging.getLogger(__name__)

# Match primus_dlrm.data.preprocessing.EVENT_TYPE_MAP / dataset.LISTEN_PLUS_THRESHOLD
LISTEN_TYPE = 0
LIKE_TYPE = 1
LISTEN_PLUS_THRESHOLD = 50

# Action-weight bits (must match hstu_config.action_weights = [1, 2, 4]).
LP_BIT = 1
LIKE_BIT = 2
SKIP_BIT = 4


class _FlatEventStore:
    """Minimal port of Primus-DLRM's FlatEventStore.

    Reads `train_sessions.parquet` and explodes per-session arrays into flat
    numpy columns + per-user `(start, end)` index arrays. Cache-compatible
    layout, but writes nothing (rebuilds from parquet each construction).
    """

    def __init__(self, sessions_df: pl.DataFrame) -> None:
        logger.info("Building flat event store from sessions...")
        sorted_sessions = sessions_df.sort(["uid", "session_id"])
        exploded = sorted_sessions.explode(
            ["item_ids", "timestamps", "event_types", "is_organic", "played_ratio_pct"]
        )

        self.flat_uid: np.ndarray = exploded["uid"].to_numpy().astype(np.int64)
        self.flat_item_ids: np.ndarray = exploded["item_ids"].to_numpy().astype(np.int64)
        self.flat_timestamps: np.ndarray = exploded["timestamps"].to_numpy().astype(np.int64)
        self.flat_event_types: np.ndarray = exploded["event_types"].to_numpy().astype(np.int64)
        self.flat_played_ratio: np.ndarray = exploded["played_ratio_pct"].to_numpy().astype(np.float32)
        self.flat_is_organic: np.ndarray = exploded["is_organic"].to_numpy().astype(np.int8)
        np.nan_to_num(self.flat_played_ratio, copy=False, nan=0.0)

        is_listen = self.flat_event_types == LISTEN_TYPE
        self.flat_is_listen_plus: np.ndarray = is_listen & (
            self.flat_played_ratio >= LISTEN_PLUS_THRESHOLD
        )
        self.flat_is_like: np.ndarray = self.flat_event_types == LIKE_TYPE
        self.flat_is_skip: np.ndarray = is_listen & (
            self.flat_played_ratio < LISTEN_PLUS_THRESHOLD
        )

        uid_changes = np.where(np.diff(self.flat_uid) != 0)[0] + 1
        starts = np.concatenate([[0], uid_changes])
        ends = np.concatenate([uid_changes, [len(self.flat_uid)]])
        uid_vals = self.flat_uid[starts]
        max_uid = int(uid_vals.max()) + 1
        self.user_start: np.ndarray = np.full(max_uid, -1, dtype=np.int64)
        self.user_end: np.ndarray = np.full(max_uid, -1, dtype=np.int64)
        self.user_start[uid_vals] = starts
        self.user_end[uid_vals] = ends
        self.num_users: int = len(uid_vals)
        self.total_events: int = len(self.flat_item_ids)
        logger.info(
            f"FlatEventStore: {self.total_events:,} events, {self.num_users:,} users"
        )


class DLRMv3YambdaDataset(DLRMv3RandomDataset):
    """Yambda-5b dataset for the DLRMv3 HSTU modules/ path.

    Args:
        hstu_config: DlrmHSTUConfig (must come from `get_hstu_configs("yambda-5b")`).
        processed_dir: directory with `train_sessions.parquet` + `item_popularity.npy`.
        metadata_dir: directory with `{artist,album}_item_mapping.parquet`.
        history_length: per-pool truncation cap (total interleaved ≤ 3 * this).
        scan_window: how far back to scan when filling each pool.
        cross_specs: list of (name, keys, num_embeddings, salt). Source of truth
            in `dlrm_v3/configs.py:YAMBDA_5B_CROSS_SPECS`.
        is_inference: passed through to base class.
    """

    def __init__(
        self,
        hstu_config: DlrmHSTUConfig,
        processed_dir: str,
        metadata_dir: str,
        history_length: int = 2048,
        scan_window: int = 20000,
        cross_specs: Optional[Sequence[Tuple[str, Sequence[str], int, int]]] = None,
        is_inference: bool = False,
        *args,
        **kwargs,
    ) -> None:
        super().__init__(hstu_config=hstu_config, is_inference=is_inference)
        self._processed_dir: str = processed_dir
        self._metadata_dir: str = metadata_dir
        self._history_length: int = history_length
        self._scan_window: int = scan_window
        self._cross_specs: List[Tuple[str, Tuple[str, ...], int, int]] = [
            (name, tuple(keys), n, s) for (name, keys, n, s) in (cross_specs or [])
        ]
        assert hstu_config.action_weights is not None
        self._action_weights: List[int] = hstu_config.action_weights

        self._load_metadata(metadata_dir)
        sessions = pl.read_parquet(os.path.join(processed_dir, "train_sessions.parquet"))
        self.store: _FlatEventStore = _FlatEventStore(sessions)
        self._build_sample_positions()

    def _load_metadata(self, metadata_dir: str) -> None:
        item_pop_path = os.path.join(metadata_dir, "item_popularity.npy")
        if os.path.exists(item_pop_path):
            item_popularity = np.load(item_pop_path)
        else:
            # Fallback: derive vocab size from the artist+album maps.
            item_popularity = None

        artist_map = pl.read_parquet(os.path.join(metadata_dir, "artist_item_mapping.parquet"))
        album_map = pl.read_parquet(os.path.join(metadata_dir, "album_item_mapping.parquet"))
        n_items = int(
            max(
                int(artist_map["item_id"].max()) + 1,
                int(album_map["item_id"].max()) + 1,
                len(item_popularity) if item_popularity is not None else 0,
            )
        )
        self.item_to_artist: np.ndarray = np.zeros(n_items, dtype=np.int64)
        valid = artist_map.filter(pl.col("item_id") < n_items)
        self.item_to_artist[valid["item_id"].to_numpy()] = valid["artist_id"].to_numpy()
        self.item_to_album: np.ndarray = np.zeros(n_items, dtype=np.int64)
        valid = album_map.filter(pl.col("item_id") < n_items)
        self.item_to_album[valid["item_id"].to_numpy()] = valid["album_id"].to_numpy()
        self.num_items: int = n_items

    def _build_sample_positions(self) -> None:
        """Restrict anchors to LISTEN events (label = listen_plus bit there is
        a real 0/1 binary signal; LIKE/DISLIKE events have no played_ratio)."""
        L = self._history_length
        starts = self.store.user_start
        ends = self.store.user_end
        # Need at least L preceding events per user.
        valid_users = np.where((ends > 0) & (ends - starts > L))[0]
        chunks: List[np.ndarray] = []
        for uid in valid_users:
            s = int(starts[uid]) + L
            e = int(ends[uid])
            if s >= e:
                continue
            ev = self.store.flat_event_types[s:e]
            local_pos = np.where(ev == LISTEN_TYPE)[0]
            if local_pos.size == 0:
                continue
            chunks.append(local_pos + s)
        if chunks:
            self._positions: np.ndarray = np.concatenate(chunks)
        else:
            self._positions = np.empty(0, dtype=np.int64)
        logger.info(f"Valid yambda training positions: {len(self._positions):,}")

    def get_item_count(self) -> int:
        return int(len(self._positions))

    def iloc(self, idx: int) -> int:
        return int(self._positions[idx])

    def load_query_samples(self, sample_list) -> None:
        max_num_candidates = (
            self._max_num_candidates_inference
            if self._is_inference
            else self._max_num_candidates
        )
        self.items_in_memory = {}
        for idx in sample_list:
            flat_pos = self.iloc(idx)
            self.items_in_memory[idx] = self._build_sample(flat_pos, max_num_candidates)
        self.last_loaded = time.time()

    def get_sample(self, idx: int) -> Tuple[KeyedJaggedTensor, KeyedJaggedTensor]:
        if idx in self.items_in_memory:
            return self.items_in_memory[idx]
        max_num_candidates = (
            self._max_num_candidates_inference
            if self._is_inference
            else self._max_num_candidates
        )
        flat_pos = self.iloc(idx)
        return self._build_sample(flat_pos, max_num_candidates)

    def _gather_interleaved_history(
        self, flat_pos: int, user_start: int
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Build a single chronologically-ordered history sequence from the 3
        behavior pools. Each event's `action_weight` carries the pool bitmask
        (LP_BIT/LIKE_BIT/SKIP_BIT). Per-pool cap = history_length // 3."""
        L = self._history_length
        per_pool = max(1, L // 3)
        scan_start = max(int(user_start), int(flat_pos) - self._scan_window)
        scan_end = int(flat_pos)
        if scan_end <= scan_start:
            empty = np.empty(0, dtype=np.int64)
            return empty, empty, empty, empty, empty

        item_ids = self.store.flat_item_ids[scan_start:scan_end]
        timestamps = self.store.flat_timestamps[scan_start:scan_end]
        is_lp = self.store.flat_is_listen_plus[scan_start:scan_end]
        is_like = self.store.flat_is_like[scan_start:scan_end]
        is_skip = self.store.flat_is_skip[scan_start:scan_end]

        # Local indices into the scan window — preserves chronological order
        # within each pool and lets us interleave by re-sorting.
        idx_all = np.arange(item_ids.shape[0], dtype=np.int64)
        lp_idx = idx_all[is_lp][-per_pool:]
        like_idx = idx_all[is_like][-per_pool:]
        skip_idx = idx_all[is_skip][-per_pool:]

        keep_local = np.concatenate([lp_idx, like_idx, skip_idx])
        if keep_local.size == 0:
            empty = np.empty(0, dtype=np.int64)
            return empty, empty, empty, empty, empty

        order = np.argsort(keep_local, kind="stable")
        keep_local = keep_local[order]

        items = item_ids[keep_local]
        ts = timestamps[keep_local]
        artists = self.item_to_artist[np.clip(items, 0, self.item_to_artist.shape[0] - 1)]
        albums = self.item_to_album[np.clip(items, 0, self.item_to_album.shape[0] - 1)]

        # Pool bitmask per kept event (LP/LIKE/SKIP are mutually exclusive in
        # the source data, but OR is safe and forward-compatible).
        weight = np.zeros(keep_local.shape[0], dtype=np.int64)
        weight[is_lp[keep_local]] |= LP_BIT
        weight[is_like[keep_local]] |= LIKE_BIT
        weight[is_skip[keep_local]] |= SKIP_BIT

        return items, artists, albums, ts, weight

    def _build_sample(
        self, flat_pos: int, max_num_candidates: int
    ) -> Tuple[KeyedJaggedTensor, KeyedJaggedTensor]:
        uid = int(self.store.flat_uid[flat_pos])
        user_start = int(self.store.user_start[uid])

        items, artists, albums, ts, weight = self._gather_interleaved_history(
            flat_pos, user_start
        )

        target_item = int(self.store.flat_item_ids[flat_pos])
        target_artist = int(
            self.item_to_artist[target_item]
            if target_item < self.item_to_artist.shape[0]
            else 0
        )
        target_album = int(
            self.item_to_album[target_item]
            if target_item < self.item_to_album.shape[0]
            else 0
        )
        target_ts = int(self.store.flat_timestamps[flat_pos])

        played_ratio = float(self.store.flat_played_ratio[flat_pos])
        is_lp = (
            int(self.store.flat_event_types[flat_pos]) == LISTEN_TYPE
            and played_ratio >= LISTEN_PLUS_THRESHOLD
        )
        # Label encoded into the candidate's action_weight via the LP bit, so
        # _get_supervision_labels_and_weights sees the right supervision.
        candidate_action_weight = LP_BIT if is_lp else 0

        cross_id_anchor: Dict[str, int] = {
            "uid": uid,
            "item_id": target_item,
            "artist_id": target_artist,
            "album_id": target_album,
            "hour_of_day": int((target_ts // 3600) % 24),
            "is_organic": int(self.store.flat_is_organic[flat_pos]),
        }
        cross_ids: Dict[str, int] = {
            name: xxhash_cross(cross_id_anchor, list(keys), n, salt)
            for (name, keys, n, salt) in self._cross_specs
        }

        # ---- Truncate UIH to fit max_seq_len budget ----
        uih_seq_len_budget = (
            self._max_seq_len
            - max_num_candidates
            - len(self._contextual_feature_to_max_length or {})
        )
        if items.shape[0] > uih_seq_len_budget:
            items = items[-uih_seq_len_budget:]
            artists = artists[-uih_seq_len_budget:]
            albums = albums[-uih_seq_len_budget:]
            ts = ts[-uih_seq_len_budget:]
            weight = weight[-uih_seq_len_budget:]
        uih_seq_len = int(items.shape[0])
        dummy_watch_time = np.zeros(uih_seq_len, dtype=np.int64)

        # ---- Build UIH KJT ----
        # Contextual features (length-1 each) iterated in the same order as
        # `_contextual_feature_to_max_length` (matches movielens reference).
        uih_kjt_values: List[int] = []
        uih_kjt_lengths: List[int] = []
        for name, length in (self._contextual_feature_to_max_length or {}).items():
            assert length == 1, f"yambda contextuals are length-1, got {name}={length}"
            if name == "uid":
                uih_kjt_values.append(uid)
            else:
                uih_kjt_values.append(int(cross_ids[name]))
            uih_kjt_lengths.append(1)

        # Sequential features — order must match the trailing entries of
        # hstu_uih_feature_names in configs.py:
        #   item_id, artist_id, album_id, action_weight, action_timestamp, dummy_watch_time
        uih_kjt_values.extend(items.tolist())
        uih_kjt_values.extend(artists.tolist())
        uih_kjt_values.extend(albums.tolist())
        uih_kjt_values.extend(weight.tolist())
        uih_kjt_values.extend(ts.tolist())
        uih_kjt_values.extend(dummy_watch_time.tolist())
        n_sequential = len(self._uih_keys) - len(self._contextual_feature_to_max_length or {})
        uih_kjt_lengths.extend([uih_seq_len] * n_sequential)

        dummy_query_time = int(ts[-1]) if uih_seq_len > 0 else target_ts
        uih_kjt_values.append(dummy_query_time)
        uih_kjt_lengths.append(1)

        uih_features_kjt = KeyedJaggedTensor(
            keys=self._uih_keys + ["dummy_query_time"],
            lengths=torch.tensor(uih_kjt_lengths, dtype=torch.long),
            values=torch.tensor(uih_kjt_values, dtype=torch.long),
        )

        # ---- Build candidates KJT ----
        # Order must match configs.py:hstu_candidate_feature_names exactly:
        #   item_candidate_id, item_candidate_artist_id, item_candidate_album_id,
        #   item_query_time, item_action_weight, item_dummy_watchtime
        candidates_kjt_lengths = max_num_candidates * torch.ones(
            len(self._candidates_keys), dtype=torch.long
        )
        candidates_kjt_values: List[int] = (
            [target_item] * max_num_candidates
            + [target_artist] * max_num_candidates
            + [target_album] * max_num_candidates
            + [dummy_query_time] * max_num_candidates
            + [candidate_action_weight] * max_num_candidates
            + [1] * max_num_candidates  # item_dummy_watchtime
        )
        candidates_features_kjt = KeyedJaggedTensor(
            keys=self._candidates_keys,
            lengths=candidates_kjt_lengths,
            values=torch.tensor(candidates_kjt_values, dtype=torch.long),
        )
        return uih_features_kjt, candidates_features_kjt
