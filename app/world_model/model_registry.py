"""V3.7.1: transactional world-model registry. Trusted controller boundary.

SQLite is authoritative; model files are derived artifacts. This module does
not execute or verify Python. The controller must verify the exact source and
snapshot before calling activate. No automatic legacy adoption.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, UTC


class ModelRegistryError(RuntimeError):
    pass


@dataclass(frozen=True)
class EvidenceSnapshot:
    digest: str
    count: int
    transitions: tuple[dict, ...]


@dataclass(frozen=True)
class ModelRecord:
    version: int
    source: str
    sha256: str
    evidence_digest: str
    evidence_count: int
    contract: str


class ModelRegistry:
    def __init__(self, db, *, env_id: str, contract: str):
        if not isinstance(env_id, str) or not env_id.strip():
            raise ValueError('Environment identity required')
        if not isinstance(contract, str) or not contract.strip():
            raise ValueError('Model contract identity required')
        self.db, self.env_id, self.contract = db, env_id, contract
        with db.connection() as conn:
            conn.execute('''CREATE TABLE IF NOT EXISTS ewm_models_v371 (
                env_id TEXT NOT NULL, version INTEGER NOT NULL CHECK(version>=1),
                source TEXT NOT NULL, sha256 TEXT NOT NULL, contract TEXT NOT NULL,
                evidence_digest TEXT NOT NULL, evidence_count INTEGER NOT NULL CHECK(evidence_count>=0),
                created_at TEXT NOT NULL, PRIMARY KEY(env_id,version))''')
            conn.execute('''CREATE TABLE IF NOT EXISTS ewm_active_v371 (
                env_id TEXT PRIMARY KEY, version INTEGER NOT NULL CHECK(version>=1))''')

    @staticmethod
    def source_hash(source: str) -> str:
        return hashlib.sha256(source.encode('utf-8')).hexdigest()

    def _snapshot(self, conn) -> EvidenceSnapshot:
        rows = conn.execute('''SELECT id,step_index,state_json,action,next_state_json,state_hash
            FROM state_transitions WHERE env_id=? ORDER BY step_index,id''', (self.env_id,)).fetchall()
        raw = [dict(r) for r in rows]
        transitions = []
        for i, r in enumerate(raw):
            if r['step_index'] != i:
                raise ModelRegistryError('Non-contiguous evidence')
            try:
                state, nxt = json.loads(r['state_json']), json.loads(r['next_state_json'])
            except (ValueError, TypeError) as exc:
                raise ModelRegistryError('Invalid evidence JSON') from exc
            if type(state) is not dict or type(nxt) is not dict or type(r['action']) is not str:
                raise ModelRegistryError('Invalid transition')
            transitions.append(dict(state=state, action=r['action'], next_state=nxt))
        digest = hashlib.sha256(json.dumps(raw,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
        return EvidenceSnapshot(digest,len(raw),tuple(transitions))

    def snapshot(self) -> EvidenceSnapshot:
        with self.db.connection() as conn:
            return self._snapshot(conn)

    def _load(self, conn) -> ModelRecord | None:
        pointer = conn.execute('SELECT version FROM ewm_active_v371 WHERE env_id=?',(self.env_id,)).fetchone()
        if pointer is None:
            if conn.execute('SELECT 1 FROM ewm_models_v371 WHERE env_id=?',(self.env_id,)).fetchone():
                raise ModelRegistryError('Missing active pointer')
            return None
        row = conn.execute('SELECT * FROM ewm_models_v371 WHERE env_id=? AND version=?', (self.env_id,pointer['version'])).fetchone()
        if row is None:
            raise ModelRegistryError('Dangling active pointer')
        if row['contract'] != self.contract or self.source_hash(row['source']) != row['sha256']:
            raise ModelRegistryError('Model integrity or contract mismatch')
        return ModelRecord(**{k:row[k] for k in ModelRecord.__dataclass_fields__})

    def load(self) -> ModelRecord | None:
        with self.db.connection() as conn:
            conn.execute('BEGIN')
            return self._load(conn)

    def activate(self, *, version: int, source: str, expected_version: int | None,
                 verified_snapshot: EvidenceSnapshot, verified_source_hash: str,
                 legacy: bool = False) -> ModelRecord:
        """Trusted caller attests strict replay; CAS prevents stale activation.

        Legacy adoption must be explicitly authorized by the caller. A normal
        initial model is permitted only with empty evidence.
        """
        if type(version) is not int or version < 1 or type(source) is not str or not source.strip():
            raise ValueError('Invalid model')
        if len(source.encode('utf-8')) > 1024*1024:
            raise ValueError('Model too large')
        digest = self.source_hash(source)
        if digest != verified_source_hash:
            raise ModelRegistryError('Verified source changed')
        # Never silently modify verified executable source through scrubbing.
        if self.db.scrub_text(source) != source:
            raise ModelRegistryError('Model source requires PII scrubbing')
        with self.db.connection() as conn:
            conn.execute('BEGIN IMMEDIATE')
            current = self._load(conn)
            if (current.version if current else None) != expected_version:
                raise ModelRegistryError('Active version changed')
            snap = self._snapshot(conn)
            if (snap.digest,snap.count) != (verified_snapshot.digest,verified_snapshot.count):
                raise ModelRegistryError('Evidence changed after verification')
            if current is None:
                if legacy:
                    if snap.count == 0:
                        raise ModelRegistryError('Legacy adoption requires evidence')
                elif version != 1 or snap.count:
                    raise ModelRegistryError('Explicit legacy migration required')
            elif legacy or version != current.version+1 or not snap.count:
                raise ModelRegistryError('Invalid version progression')
            conn.execute('INSERT INTO ewm_models_v371 VALUES(?,?,?,?,?,?,?,?)',
                         (self.env_id,version,source,digest,self.contract,snap.digest,snap.count,datetime.now(UTC).isoformat()))
            conn.execute('INSERT INTO ewm_active_v371 VALUES(?,?) ON CONFLICT(env_id) DO UPDATE SET version=excluded.version', (self.env_id,version))
            return ModelRecord(version,source,digest,snap.digest,snap.count,self.contract)
