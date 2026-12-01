import hashlib
import json
import os
import re
import sqlite3
import struct
import tempfile
import unicodedata
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from encoder_utils import encode_images, encode_texts


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
TOKEN = re.compile(r"[^\W_]+", re.UNICODE)
QUOTED_TEXT = re.compile(r'"([^"\r\n]*)"|“([^”\r\n]*)”')
NEGATION = {"avoid", "exclude", "excluding", "except", "no", "not", "without"}
NEGATION_SCOPE = re.compile(r"(?P<exclude>\b(?:avoid|exclude|excluding|except|no|without|rather\s+than|instead\s+of|"
                            r"not(?!\s+(?:only|just|merely)\b))\b)|[;!?\r\n]|\.(?!\d)|\bbut\b", re.IGNORECASE)
AMBIGUOUS_NEGATION = re.compile(r"\b(?:is|are|was|were|be|been)\s+not\b|\b(?:isn|aren|wasn|weren)[’']t\b", re.IGNORECASE)
ROUTER_VERSION = "scoped-alias-v2"
METHODS = ("base", "centroid", "blend", "residual", "kernel")


@dataclass(frozen=True)
class Asset:
    id: str
    group: str
    path: str


@dataclass(frozen=True)
class Concept:
    name: str
    aliases: tuple
    description: str
    support: np.ndarray
    support_ids: frozenset
    support_groups: frozenset
    excluded_aliases: tuple = ()


@dataclass(frozen=True)
class Gallery:
    space: dict
    assets: tuple
    vectors: np.ndarray


@dataclass(frozen=True)
class SearchHits:
    hits: tuple
    routed: tuple
    effective_query: str | None
    eligible_count: int


def unit(vectors):
    values = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(values, axis=-1, keepdims=True)
    if not np.isfinite(values).all() or not np.isfinite(norms).all() or np.any(norms <= 1e-9):
        raise ValueError("Expected finite, nonzero vectors")
    return values / norms


def vector_matrix(vectors, dimension):
    matrix = np.asarray(vectors, dtype=np.float32)
    if matrix.ndim != 2 or matrix.shape[1] != dimension or not len(matrix):
        raise ValueError(f"Expected a nonempty matrix with {dimension} columns")
    return unit(matrix)


def mean_direction(vectors):
    mean = np.asarray(vectors, dtype=np.float32).mean(axis=0)
    if np.linalg.norm(mean) <= 1e-9:
        return np.zeros_like(mean)
    return unit(mean)


def open_image(path):
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def asset_id(image):
    digest = hashlib.sha256(struct.pack(">II", *image.size))
    digest.update(image.tobytes())
    return digest.hexdigest()


def open_indexed_image(asset):
    image = open_image(asset.path)
    if asset_id(image) != asset.id:
        raise ValueError(f"Image content changed since indexing: {Path(asset.path).name}")
    return image


def index_images(paths, model, processor, groups=None, batch_size=16):
    if batch_size < 1:
        raise ValueError("Batch size must be positive")
    groups = groups or {}
    assets = {}
    pending = []
    embeddings = []
    for path in map(Path, paths):
        image = open_image(path)
        identifier = asset_id(image)
        group = str(groups.get(str(path), identifier)).strip()
        if not group:
            raise ValueError(f"Empty source group for {path}")
        if identifier in assets:
            if assets[identifier].group != group:
                raise ValueError(f"Identical image has conflicting group IDs: {path}")
            continue
        assets[identifier] = Asset(identifier, group, str(path.resolve()))
        pending.append(image)
        if len(pending) == batch_size:
            embeddings.append(encode_images(model, processor, pending).cpu().numpy())
            pending = []
    if pending:
        embeddings.append(encode_images(model, processor, pending).cpu().numpy())
    if not embeddings:
        raise ValueError("No images found")
    order = sorted(range(len(assets)), key=list(assets).__getitem__)
    rows = list(assets.values())
    return tuple(rows[i] for i in order), np.concatenate(embeddings)[order]


def save_gallery(path, space, assets, vectors, *, relative_paths=False):
    destination = Path(path).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    matrix = vector_matrix(vectors, space["dimension"])
    if len(assets) != len(matrix) or len({asset.id for asset in assets}) != len(assets):
        raise ValueError("The gallery requires one embedding per unique asset")
    def stored_path(asset):
        source = Path(asset.path)
        if relative_paths and source.is_absolute() and source.drive.casefold() == destination.drive.casefold():
            return os.path.relpath(source, destination.parent)
        return asset.path

    metadata = json.dumps({"schema": 1, "space": space, "path_base": "index" if relative_paths else "cwd",
                           "assets": [[a.id, a.group, stored_path(a)] for a in assets]})
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=destination.parent, suffix=".npz", delete=False) as handle:
            temporary = Path(handle.name)
            np.savez(handle, metadata=metadata, vectors=matrix)
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def load_gallery(path, expected_space):
    path = Path(path).resolve()
    with np.load(path, allow_pickle=False) as archive:
        if "metadata" not in archive:
            raise ValueError("Legacy gallery cache. Rebuild it with cache_gallery.py.")
        metadata = json.loads(archive["metadata"].item())
        if metadata["schema"] != 1 or metadata["space"] != expected_space:
            raise ValueError("Gallery embedding space differs. Select the matching model and runtime or rebuild the gallery.")
        assets = tuple(Asset(*row) for row in metadata["assets"])
        if metadata.get("path_base") == "index":
            assets = tuple(Asset(a.id, a.group, str((path.parent / a.path).resolve())) for a in assets)
        matrix = np.asarray(archive["vectors"],dtype=np.float32)
        if matrix.ndim!=2 or matrix.shape[1]!=expected_space["dimension"] or not len(matrix):
            raise ValueError(f"Invalid gallery matrix for dimension {expected_space['dimension']}")
        for start in range(0,len(matrix),32768):
            block = matrix[start:start+32768]
            block[:] = unit(block)
    if len(assets) != len(matrix) or len({a.id for a in assets}) != len(assets) or any(not a.group or not a.id for a in assets):
        raise ValueError("Corrupt gallery asset metadata")
    matrix.setflags(write=False)
    return Gallery(expected_space, assets, matrix)


def tokens(text):
    return tuple(unicodedata.normalize("NFKC", match.group()).casefold() for match in TOKEN.finditer(text))


class ConceptStore:
    def __init__(self, path, space):
        self.path = Path(path)
        self.space = space
        self.space_key = json.dumps(space, sort_keys=True, separators=(",", ":"))

    def register(self, name, aliases, description, assets, vectors, *, excluded_aliases=()):
        key = " ".join(tokens(name))
        if not key:
            raise ValueError("Concept name must contain a letter or number")
        names = tuple(dict.fromkeys(alias.strip() for alias in (name, *aliases) if tokens(alias)))
        excluded = tuple(dict.fromkeys(alias.strip() for alias in excluded_aliases if tokens(alias)))
        matrix = vector_matrix(vectors, self.space["dimension"])
        if len(matrix) != len(assets):
            raise ValueError("Every support image requires one embedding")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path, timeout=30)) as connection, connection:
            connection.execute("PRAGMA foreign_keys = ON")
            connection.execute("BEGIN IMMEDIATE")
            connection.execute(
                "CREATE TABLE IF NOT EXISTS concepts (space TEXT, key TEXT, name TEXT, aliases TEXT, description TEXT, "
                "excluded_aliases TEXT NOT NULL DEFAULT '[]', PRIMARY KEY(space, key))"
            )
            if not connection.execute("SELECT 1 FROM pragma_table_info('concepts') WHERE name='excluded_aliases'").fetchone():
                connection.execute("ALTER TABLE concepts ADD COLUMN excluded_aliases TEXT NOT NULL DEFAULT '[]'")
            connection.execute(
                "CREATE TABLE IF NOT EXISTS supports (space TEXT, key TEXT, id TEXT, group_id TEXT, embedding BLOB, "
                "PRIMARY KEY(space, key, id), UNIQUE(space, key, group_id), "
                "FOREIGN KEY(space, key) REFERENCES concepts(space, key))"
            )
            existing = connection.execute("SELECT aliases, description, excluded_aliases FROM concepts WHERE space=? AND key=?",
                                          (self.space_key, key)).fetchone()
            if existing:
                names = tuple(dict.fromkeys((*json.loads(existing[0]), *names)))
                description = description.strip() or existing[1]
                excluded = tuple(dict.fromkeys((*json.loads(existing[2]), *excluded)))
            candidates = {tokens(alias) for alias in names}
            if candidates.intersection(tokens(alias) for alias in excluded):
                raise ValueError("A concept cannot both register and exclude the same alias")
            for owner, enrolled_aliases in connection.execute(
                "SELECT name, aliases FROM concepts WHERE space=? AND key<>?", (self.space_key, key),
            ):
                if candidates.intersection(tokens(alias) for alias in json.loads(enrolled_aliases)):
                    raise ValueError(f"An alias is already registered to {owner!r}. Use a distinct name or alias.")
            connection.execute(
                "INSERT INTO concepts (space, key, name, aliases, description, excluded_aliases) VALUES (?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(space,key) DO UPDATE SET name=excluded.name, aliases=excluded.aliases, "
                "description=excluded.description, excluded_aliases=excluded.excluded_aliases",
                (self.space_key, key, name.strip(), json.dumps(names), description.strip(), json.dumps(excluded)),
            )
            for asset, vector in zip(assets, matrix):
                stored = connection.execute(
                    "SELECT group_id FROM supports WHERE space=? AND key=? AND id=?", (self.space_key, key, asset.id),
                ).fetchone()
                if stored and stored[0] != asset.group:
                    raise ValueError(f"An enrolled image already belongs to group {stored[0]!r}")
                if not stored:
                    try:
                        connection.execute(
                            "INSERT INTO supports VALUES (?, ?, ?, ?, ?)",
                            (self.space_key, key, asset.id, asset.group, vector.astype("<f4", copy=False).tobytes()),
                        )
                    except sqlite3.IntegrityError as error:
                        raise ValueError(f"Enroll one representative per source group: {asset.group!r}") from error
        return key

    def load(self):
        if self.path.is_dir():
            raise ValueError("Expected a concept database file. Re-enroll legacy support images into a SQLite database.")
        if not self.path.is_file():
            return ()
        with closing(sqlite3.connect(self.path, timeout=30)) as connection:
            connection.execute("BEGIN")
            if not connection.execute("SELECT 1 FROM sqlite_master WHERE name='concepts'").fetchone():
                return ()
            has_exclusions = connection.execute("SELECT 1 FROM pragma_table_info('concepts') WHERE name='excluded_aliases'").fetchone()
            exclusion_field = "excluded_aliases" if has_exclusions else "'[]'"
            rows = connection.execute(f"SELECT key, name, aliases, description, {exclusion_field} FROM concepts WHERE space=? ORDER BY key",
                                      (self.space_key,)).fetchall()
            if not rows:
                prior = connection.execute("SELECT DISTINCT space FROM concepts")
                if any(json.loads(metadata)["model"] == self.space["model"] for metadata, in prior):
                    raise ValueError("Concept embeddings use another revision or runtime. Re-enroll their source images with the current encoder.")
            by_key = {}
            for key, identifier, group, vector in connection.execute(
                "SELECT key, id, group_id, embedding FROM supports WHERE space=? ORDER BY key,id", (self.space_key,),
            ):
                by_key.setdefault(key, []).append((identifier, group, np.frombuffer(vector, dtype="<f4")))
        concepts = []
        for key, name, aliases, description, excluded in rows:
            identifiers, groups, vectors = zip(*by_key[key])
            matrix = vector_matrix(vectors, self.space["dimension"])
            matrix.setflags(write=False)
            concepts.append(Concept(name, tuple(json.loads(aliases)), description, matrix, frozenset(identifiers), frozenset(groups),
                                    tuple(json.loads(excluded))))
        return tuple(concepts)


def alias_index(concepts):
    aliases = {}
    for index, concept in enumerate(concepts):
        for alias in concept.aliases:
            phrase = tokens(alias)
            if phrase:
                aliases.setdefault(phrase, set()).add(index)
        for alias in concept.excluded_aliases:
            phrase = tokens(alias)
            if phrase:
                aliases.setdefault(phrase, set())
    return aliases, sorted(set(map(len, aliases)), reverse=True)


def negative_intervals(text, offset=0):
    intervals = []
    start = None
    for match in NEGATION_SCOPE.finditer(text):
        if match.group("exclude"):
            if start is None:
                start = match.start()
        elif start is not None:
            intervals.append((offset + start, offset + match.start()))
            start = None
    if start is not None:
        intervals.append((offset + start, offset + len(text)))
    return intervals


def route_query(query, concepts, index=None):
    matches = list(TOKEN.finditer(query))
    words = tokens(query)
    aliases, lengths = alias_index(concepts) if index is None else index
    outside_quotes = QUOTED_TEXT.sub(lambda match: " " * len(match.group()), query)
    excluded_spans = negative_intervals(outside_quotes)
    if AMBIGUOUS_NEGATION.search(outside_quotes) or (excluded_spans and any(mark in outside_quotes for mark in ('"', '“', '”'))):
        return (), query
    for quote in QUOTED_TEXT.finditer(query):
        group = 1 if quote.group(1) is not None else 2
        excluded_spans.extend(negative_intervals(quote.group(group), quote.start(group)))
    replacements = []
    found = []
    position = 0
    while position < len(words):
        for length in lengths:
            if position + length > len(words):
                continue
            owners = aliases.get(words[position:position+length])
            if owners is None:
                continue
            start, end = matches[position].start(), matches[position+length-1].end()
            if owners and not any(left < end and start < right for left, right in excluded_spans):
                if len(owners) != 1:
                    return (), query
                owner = next(iter(owners))
                concept = concepts[owner]
                found.append(owner)
                if concept.description:
                    replacements.append((start, end, concept.description))
            position += length
            break
        else:
            position += 1
    for start, end, text in reversed(replacements):
        query = query[:start] + text + query[end:]
    return tuple(concepts[index] for index in dict.fromkeys(found)), query


def scoring_query(query, supports=(), method="blend", weight=.25, beta=5.5, residuals=()):
    if method not in METHODS or not np.isfinite(weight) or weight < 0 or not np.isfinite(beta) or beta <= 0:
        raise ValueError("Invalid scoring method, weight or kernel temperature")
    if method == "base" or not supports or (weight == 0 and method != "centroid"):
        return query
    if method == "kernel":
        return None
    if method == "residual":
        if len(residuals) != len(supports):
            raise ValueError("Residual scoring needs one frozen category residual per concept")
        query_vector = query + weight * np.mean(residuals, axis=0)
    else:
        centroid = mean_direction([mean_direction(s) for s in supports])
        if not np.any(centroid):
            return query
        query_vector = centroid if method == "centroid" else query + weight * centroid
    return query_vector


def score_catalog(vectors, query, supports=(), method="blend", weight=.25, beta=5.5, residuals=()):
    query_vector = scoring_query(query, supports, method, weight, beta, residuals)
    if query_vector is not None:
        return vectors @ query_vector
    scores = vectors @ query
    for start in range(0, len(vectors), 8192):
        block = vectors[start:start+8192]
        memory = sum(np.exp(beta*(block @ s.T - 1)).mean(axis=1) for s in supports)
        scores[start:start+len(block)] += weight * memory / len(supports)
    return scores


def top_indices(scores, top_k):
    if top_k < 1:
        raise ValueError("top_k must be positive")
    if top_k >= len(scores):
        return np.argsort(-scores, kind="stable")
    boundary = np.partition(scores, len(scores)-top_k)[len(scores)-top_k]
    above = np.flatnonzero(scores > boundary)
    tied = np.flatnonzero(scores == boundary)[:top_k-len(above)]
    selected = np.concatenate((above, tied))
    return selected[np.argsort(-scores[selected], kind="stable")]


class SearchEngine:
    def __init__(self, gallery, concepts=()):
        self.gallery = gallery
        self.concepts = tuple(concepts)
        self.aliases = alias_index(self.concepts)
        excluded_ids = set().union(*(c.support_ids for c in self.concepts))
        excluded_groups = set().union(*(c.support_groups for c in self.concepts))
        excluded = np.fromiter((a.id in excluded_ids or a.group in excluded_groups for a in gallery.assets), dtype=bool, count=len(gallery.assets))
        self.excluded = np.flatnonzero(excluded)
        self.eligible = np.flatnonzero(~excluded)

    def search(self, model, processor, text=None, image=None, top_k=20, method="blend", weight=.25, index=None):
        if getattr(model, "retrieval_space", None) != self.gallery.space:
            raise ValueError("The query encoder and gallery embedding space must match")
        if index is not None and index.gallery is not self.gallery:
            raise ValueError("The search index must refer to this gallery snapshot")
        if (text is None) == (image is None) or (text is not None and not text.strip()):
            raise ValueError("Provide exactly one nonempty text or image query")
        if method not in {"base", "blend", "centroid", "kernel"}:
            raise ValueError("Choose base, blend, centroid or kernel")
        if top_k < 1:
            raise ValueError("top_k must be positive")
        routed = ()
        effective = text
        if text is not None:
            if method != "base" and (weight > 0 or method == "centroid"):
                routed, effective = route_query(text, self.concepts, self.aliases)
            query = encode_texts(model, processor, effective)[0].cpu().numpy()
        else:
            query = encode_images(model, processor, image)[0].cpu().numpy()
        supports = tuple(concept.support for concept in routed)
        query_vector = scoring_query(query, supports, method, weight)
        if index is not None and query_vector is not None:
            indices, values = index.search(query_vector, self.excluded, top_k)
        else:
            scores = self.gallery.vectors @ query_vector if query_vector is not None else score_catalog(self.gallery.vectors, query, supports, method, weight)
            eligible_scores = scores[self.eligible] if len(self.excluded) else scores
            indices = self.eligible[top_indices(eligible_scores, top_k)]
            values = scores[indices]
        return SearchHits(tuple((self.gallery.assets[i], float(value)) for i,value in zip(indices,values)),
                          tuple(c.name for c in routed), effective, len(self.eligible))
