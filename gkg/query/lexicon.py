"""Entity lexicon: alias index over graph nodes, used for entity linking at query time and to
spot entity mentions in retrieved text."""

from __future__ import annotations

from gkg.domain import Node
from gkg.names import compact, core, norm, person_parts, trigram_cosine, versions
from gkg.text import tokens


class Lexicon:
    def __init__(self, nodes: list[Node]) -> None:
        self.nodes = {n.id: n for n in nodes}
        self._alias: dict[str, set[str]] = {}
        self._core: dict[str, set[str]] = {}
        for n in nodes:
            for name in [n.name, *n.aliases]:
                for key in {norm(name), compact(name)}:
                    if key:
                        self._alias.setdefault(key, set()).add(n.id)
                if n.type != "Person" and core(name):
                    self._core.setdefault(core(name), set()).add(n.id)
        self._max_len = max((len(k.split()) for k in self._alias), default=1)

    def __len__(self) -> int:
        return len(self.nodes)

    def _pick(self, ids: set[str], type_hint: str | None) -> Node | None:
        cands = sorted((self.nodes[i] for i in ids), key=lambda n: n.id)
        if type_hint:
            typed = [n for n in cands if n.type == type_hint]
            cands = typed or cands
        return cands[0] if cands else None

    def link(self, mention: str, type_hint: str | None = None, min_score: float = 0.72) -> Node | None:
        """Map a surface mention to a node: exact alias, then core name, then person surname
        rules, then trigram similarity. Returns None rather than a weak guess."""
        if not mention.strip():
            return None
        for key in (norm(mention), compact(mention)):
            if key in self._alias:
                return self._pick(self._alias[key], type_hint)
        c = core(mention)
        if c and c in self._core:
            same_version = {i for i in self._core[c]
                            if not versions(mention) or versions(self.nodes[i].name) == versions(mention)}
            if same_version:
                return self._pick(same_version, type_hint)
        mp = person_parts(mention)
        best: tuple[float, Node | None] = (0.0, None)
        for n in self.nodes.values():
            if type_hint and n.type != type_hint:
                continue
            for name in [n.name, *n.aliases]:
                if n.type == "Person" and mp:
                    np_ = person_parts(name)
                    if not np_ or np_[1] != mp[1]:
                        continue  # 'Mark Bellamy' must never link to 'Marcus Bell'
                score = trigram_cosine(mention, name)
                if score > best[0]:
                    best = (score, n)
        return best[1] if best[0] >= min_score else None

    def find_mentions(self, text: str) -> list[tuple[str, str]]:
        """Longest-match scan for known aliases. Returns (node_id, matched alias) in order."""
        toks = tokens(text)
        out: list[tuple[str, str]] = []
        i = 0
        while i < len(toks):
            for n in range(min(self._max_len, len(toks) - i), 0, -1):
                key = " ".join(toks[i : i + n])
                ids = self._alias.get(key)
                if ids and (n > 1 or len(key) > 2):
                    for nid in sorted(ids):
                        out.append((nid, key))
                    i += n
                    break
            else:
                i += 1
        return out

    def ids_in(self, text: str) -> list[str]:
        seen: list[str] = []
        for nid, _ in self.find_mentions(text):
            if nid not in seen:
                seen.append(nid)
        return seen
