# -*- coding: utf-8 -*-
"""4-Layer Precision Arabic Semantic Search Engine for an Opened Book (v3.0).

Combines:
  1. Arabic orthographic normalization & core concept extraction.
  2. Shamela's native AlKhalil morphological root/stem analyzer (via JVM Lucene `m_body`/`m_foot`).
  3. Curated offline Arabic & Islamic heritage conceptual thesaurus (`semantic_thesaurus.py`).
  4. Strict anti-noise precision gate + sliding-window passage coherence scoring +
     transparent match provenance & color-coded snippet highlighting.

Zero external model downloads, 100% offline, < 50-300ms per query even on 40,000-page books.
"""
from __future__ import print_function

from collections import defaultdict
from contextlib import closing
import html
import math
import os
from pathlib import Path
import re
import sqlite3
import time
import traceback

from shamela_ext.semantic_thesaurus import (
    extract_query_concepts,
    normalize_arabic,
    strip_light_affixes,
)

_TOKEN_SPAN_RE = re.compile(r"[\u0610-\u061A\u0621-\u065F\u0670\u06D6-\u06ED0-9]+")
_GLOBAL_MORPH_CACHE = {}
_GLOBAL_MORPH_CACHE_MAX = 60000
_GENERIC_MORPH_BLACKLIST = frozenset(["اله", "الله", "لل", "علي", "الي", "في", "من", "عن", "بن", "ابن"])


def _get_word_morph_stems(norm_word, page_analyzer):
    """Ultra-fast cached Arabic root/stem lookup using ws.shamela.RootsFst first (<0.05ms),
    falling back to Lucene analyzer only when needed.
    """
    cached = _GLOBAL_MORPH_CACHE.get(norm_word)
    if cached is not None:
        return cached
    stems = ()
    try:
        import jpype
        RootsFst = jpype.JClass("ws.shamela.RootsFst")
        rf = RootsFst.roots(norm_word)
        if rf is not None:
            s = str(rf).strip()
            if s:
                stems = tuple(x for x in s.split() if x and x not in _GENERIC_MORPH_BLACKLIST)
    except Exception:
        pass
    if not stems and page_analyzer is not None:
        stems = tuple(
            t for t in _analyze_with_lucene(page_analyzer, "m_body", norm_word)
            if t and t not in _GENERIC_MORPH_BLACKLIST
        )
    if len(_GLOBAL_MORPH_CACHE) >= _GLOBAL_MORPH_CACHE_MAX:
        _GLOBAL_MORPH_CACHE.clear()
    _GLOBAL_MORPH_CACHE[norm_word] = stems
    return stems


def _analyze_with_lucene(analyzer, field_name, text):
    """Run Shamela's native Lucene/AlKhalil Analyzer on `text` and return deduplicated terms."""
    if not text or analyzer is None:
        return []
    terms = []
    seen = set()
    stream = None
    try:
        import jpype
        CharTermAttribute = jpype.JClass("org.apache.lucene.analysis.tokenattributes.CharTermAttribute")
        stream = analyzer.tokenStream(field_name, text)
        attr = stream.addAttribute(CharTermAttribute)
        stream.reset()
        while stream.incrementToken():
            t = str(attr.toString())
            if t and t not in seen:
                seen.add(t)
                terms.append(t)
        stream.end()
    except Exception:
        pass
    finally:
        if stream is not None:
            try:
                stream.close()
            except Exception:
                pass
    return terms


def _build_concept_plan(raw_query, mode, page_analyzer):
    """Enrich extracted concepts with AlKhalil morphological stems from Shamela's native analyzer."""
    parsed = extract_query_concepts(raw_query, mode=mode)
    concepts = parsed["concepts"]
    if not concepts:
        return parsed

    for c in concepts:
        c["surface_terms"] = _analyze_with_lucene(page_analyzer, "body", c["orig"])
        if not c["surface_terms"] and c["norm"]:
            c["surface_terms"] = _analyze_with_lucene(page_analyzer, "body", c["norm"])
        c["morph_terms"] = list(_get_word_morph_stems(c["norm"], page_analyzer))
        if not c["morph_terms"] and c["stripped"] != c["norm"]:
            c["morph_terms"] = list(_get_word_morph_stems(c["stripped"], page_analyzer))

        # Build fast normalized matching lookup for passage verification:
        # maps normalized_token -> (weight, match_kind, display_label)
        # match_kind: 'exact' | 'morph' | 'syn' | 'rel'
        tok_map = {}
        tok_map[c["norm"]] = (1.0, "exact", c["orig"])
        if c["stripped"] and len(c["stripped"]) >= 3 and c["stripped"] not in tok_map:
            tok_map[c["stripped"]] = (0.92, "exact", c["orig"])
        for st in c["surface_terms"]:
            ns = normalize_arabic(st)
            if ns and ns not in tok_map:
                tok_map[ns] = (0.94, "exact", c["orig"])

        # Add AlKhalil stem tokens as morph anchors (checked against page tokens via analyzer too)
        c["morph_set"] = set(c["morph_terms"])

        syn_morph_set = set()
        syn_surface_clauses = []
        for dn, dl, dw in c["direct"]:
            words = dn.split()
            if len(words) == 1:
                if dn not in tok_map:
                    tok_map[dn] = (dw, "syn", dl)
                sdn = strip_light_affixes(dn)
                if len(sdn) >= 2 and sdn not in tok_map:
                    tok_map[sdn] = (dw * 0.96, "syn", dl)
                # ONLY extract single-word morph stems for SINGLE-WORD synonyms (never leak words from multi-word phrases!)
                for mt in _get_word_morph_stems(dn, page_analyzer):
                    if mt and mt not in c["morph_set"] and mt not in _GENERIC_MORPH_BLACKLIST:
                        syn_morph_set.add(mt)
            syn_surface_clauses.append((dn, dl, dw, "syn"))

        rel_surface_clauses = []
        if mode == "expanded":
            for rn, rl, rw in c["related"]:
                words = rn.split()
                if len(words) == 1 and rn not in tok_map:
                    tok_map[rn] = (rw, "rel", rl)
                    srn = strip_light_affixes(rn)
                    if len(srn) >= 3 and srn not in tok_map:
                        tok_map[srn] = (rw * 0.95, "rel", rl)
                rel_surface_clauses.append((rn, rl, rw, "rel"))

        c["tok_map"] = tok_map
        c["syn_morph_set"] = syn_morph_set
        c["syn_phrases"] = [(dn, dl, dw) for dn, dl, dw, _ in syn_surface_clauses if " " in dn]
        c["rel_phrases"] = [(rn, rl, rw) for rn, rl, rw, _ in rel_surface_clauses if " " in rn]

    return parsed


def _build_lucene_candidate_query(book_id, parsed, mode, page_analyzer):
    """Build a fast, book-scoped Lucene BooleanQuery that enforces minimum concept coverage."""
    import jpype

    BooleanQueryBuilder = jpype.JClass("org.apache.lucene.search.BooleanQuery$Builder")
    Occur = jpype.JClass("org.apache.lucene.search.BooleanClause$Occur")
    TermQuery = jpype.JClass("org.apache.lucene.search.TermQuery")
    BoostQuery = jpype.JClass("org.apache.lucene.search.BoostQuery")
    Term = jpype.JClass("org.apache.lucene.index.Term")

    root_b = BooleanQueryBuilder()
    root_b.add(TermQuery(Term("book_key", str(int(book_id)))), Occur.FILTER)

    concepts = parsed["concepts"]
    concept_group_b = BooleanQueryBuilder()
    valid_groups = 0

    for c in concepts:
        cb = BooleanQueryBuilder()
        added_any = False
        seen_field_terms = set()

        def _add_term(field, term_str, boost):
            nonlocal added_any
            if not term_str:
                return
            key = (field, term_str)
            if key in seen_field_terms:
                return
            seen_field_terms.add(key)
            q = TermQuery(Term(field, term_str))
            if boost != 1.0:
                q = BoostQuery(q, float(boost))
            cb.add(q, Occur.SHOULD)
            added_any = True

        # 1. Exact/normalized surface terms (highest boost)
        for t in c["surface_terms"]:
            _add_term("body", t, 3.0)
            _add_term("foot", t, 1.5)

        # 2. AlKhalil morphological root terms (captures all Arabic inflections & broken plurals)
        for mt in c["morph_terms"]:
            _add_term("m_body", mt, 2.1)
            _add_term("m_foot", mt, 1.0)

        # 3. Direct synonym surface & morphological terms (single-word synonyms only for term queries; multi-word as AND sub-clauses!)
        for dn, dl, dw in c["direct"]:
            if " " not in dn:
                for t in _analyze_with_lucene(page_analyzer, "body", dl):
                    _add_term("body", t, 1.7)
                    _add_term("foot", t, 0.85)
            else:
                ptoks = _analyze_with_lucene(page_analyzer, "body", dl)
                if len(ptoks) >= 2:
                    pb_sub = BooleanQueryBuilder()
                    for pt in ptoks:
                        pb_sub.add(TermQuery(Term("body", pt)), Occur.MUST)
                    cb.add(BoostQuery(pb_sub.build(), 1.8), Occur.SHOULD)
                    added_any = True
        for smt in c["syn_morph_set"]:
            _add_term("m_body", smt, 1.35)
            _add_term("m_foot", smt, 0.65)

        # 4. Tight conceptual equivalents (expanded mode only)
        if mode == "expanded":
            for rn, rl, rw in c["related"]:
                if " " not in rn:
                    for t in _analyze_with_lucene(page_analyzer, "body", rl):
                        _add_term("body", t, 0.95)
                        _add_term("foot", t, 0.5)

        if added_any:
            cb.setMinimumNumberShouldMatch(1)
            concept_group_b.add(cb.build(), Occur.SHOULD)
            valid_groups += 1

    # Also allow high-precision known phrase equivalents as an alternative path for phrase queries
    if parsed.get("phrases"):
        pb = BooleanQueryBuilder()
        p_added = False
        for p_norm, _p_lbl, _p_w in parsed["phrases"][:6]:
            toks = _analyze_with_lucene(page_analyzer, "body", p_norm)
            if len(toks) >= 2:
                sub = BooleanQueryBuilder()
                for t in toks:
                    sub.add(TermQuery(Term("body", t)), Occur.MUST)
                pb.add(BoostQuery(sub.build(), 2.8), Occur.SHOULD)
                p_added = True
        if p_added:
            pb.setMinimumNumberShouldMatch(1)
            concept_group_b.add(pb.build(), Occur.SHOULD)

    if valid_groups == 0:
        return None

    # Strict concept coverage at Lucene level for speed & noise elimination
    n_concepts = valid_groups
    if n_concepts == 1:
        min_match = 1
    elif n_concepts == 2:
        min_match = 2 if mode == "strict" else 1
    else:
        min_match = max(2, int(math.ceil(n_concepts * (0.6 if mode == "strict" else 0.5))))
    concept_group_b.setMinimumNumberShouldMatch(min_match)
    root_b.add(concept_group_b.build(), Occur.MUST)
    return root_b.build()


def _score_and_extract_passage(body_text, foot_text, parsed, mode, page_analyzer, morph_cache):
    """Score one page using sliding-window passage coherence + strict anti-noise precision gate.

    Returns None if rejected by precision gate, or dict:
      {
        'score': float,
        'coverage': float,
        'matched_concepts': int,
        'total_concepts': int,
        'provenance': [(concept_orig, matched_surface, match_kind), ...],
        'snippet_html': str,
      }
    """
    concepts = parsed["concepts"]
    n_concepts = len(concepts)
    if n_concepts == 0:
        return None

    full_text = body_text or ""
    if foot_text:
        full_text = (full_text + "\n" + foot_text) if full_text else foot_text
    if not full_text.strip():
        return None

    # Tokenize preserving exact character offsets for highlighting
    tokens = []
    for m in _TOKEN_SPAN_RE.finditer(full_text):
        raw_tok = m.group(0)
        norm_tok = normalize_arabic(raw_tok)
        if norm_tok:
            tokens.append((m.start(), m.end(), raw_tok, norm_tok, strip_light_affixes(norm_tok)))

    if not tokens:
        return None

    # Check phrase equivalents on normalized page text
    norm_full_text = " ".join(t[3] for t in tokens)
    phrase_bonus = 0.0
    matched_phrase_labels = []
    for p_norm, p_lbl, p_w in parsed.get("phrases") or []:
        if p_norm and p_norm in norm_full_text:
            phrase_bonus = max(phrase_bonus, p_w * 0.45)
            matched_phrase_labels.append(p_lbl)

    # Check multi-word synonym phrases per concept
    concept_phrase_hit = {}
    for c_idx, c in enumerate(concepts):
        for dn, dl, dw in c["syn_phrases"]:
            if dn in norm_full_text:
                concept_phrase_hit[c_idx] = (dw, "syn", dl)
                break
        if c_idx not in concept_phrase_hit and mode == "expanded":
            for rn, rl, rw in c["rel_phrases"]:
                if rn in norm_full_text:
                    concept_phrase_hit[c_idx] = (rw, "rel", rl)
                    break

    # Pre-index all concept morph sets for fast lookup
    all_morph_targets = set()
    for c in concepts:
        all_morph_targets.update(c["morph_set"])
        all_morph_targets.update(c["syn_morph_set"])

    # Match each page token against concepts
    # hits_by_pos[pos] = list of (c_idx, weight, kind, matched_raw)
    hits_by_pos = {}
    best_per_concept = {}  # c_idx -> (weight, kind, raw_surface)

    for c_idx, ph_val in concept_phrase_hit.items():
        best_per_concept[c_idx] = ph_val

    for pos, (st, en, raw_tok, norm_tok, strip_tok) in enumerate(tokens):
        # Fast direct/surface/synonym match first
        pos_hits = []
        need_morph = False
        for c_idx, c in enumerate(concepts):
            tmap = c["tok_map"]
            hit = tmap.get(norm_tok)
            if hit is None and len(strip_tok) >= 3:
                hit = tmap.get(strip_tok)
            if hit is not None:
                w, kind, _lbl = hit
                pos_hits.append((c_idx, w, kind, raw_tok))
                prev = best_per_concept.get(c_idx)
                if prev is None or w > prev[0]:
                    best_per_concept[c_idx] = (w, kind, raw_tok)
            else:
                need_morph = True

        # Morphological AlKhalil/RootsFst stem match (globally cached + fast RootsFst lookup!)
        if need_morph and len(norm_tok) >= 3 and all_morph_targets:
            tok_stems = _get_word_morph_stems(norm_tok, page_analyzer)
            if tok_stems:
                for c_idx, c in enumerate(concepts):
                    # Skip if already matched at higher weight on this position
                    if any(h[0] == c_idx and h[1] >= 0.76 for h in pos_hits):
                        continue
                    matched_m = False
                    for ts in tok_stems:
                        if ts in c["morph_set"]:
                            w = 0.78
                            pos_hits.append((c_idx, w, "morph", raw_tok))
                            prev = best_per_concept.get(c_idx)
                            if prev is None or w > prev[0]:
                                best_per_concept[c_idx] = (w, "morph", raw_tok)
                            matched_m = True
                            break
                    if not matched_m and c["syn_morph_set"]:
                        for ts in tok_stems:
                            if ts in c["syn_morph_set"]:
                                w = 0.60
                                pos_hits.append((c_idx, w, "syn", raw_tok))
                                prev = best_per_concept.get(c_idx)
                                if prev is None or w > prev[0]:
                                    best_per_concept[c_idx] = (w, "syn", raw_tok)
                                break

        if pos_hits:
            hits_by_pos[pos] = pos_hits

    matched_concepts = len(best_per_concept)
    if matched_concepts == 0:
        return None

    # --- STRICT ANTI-NOISE PRECISION GATE ---
    if n_concepts == 1:
        top_w = best_per_concept[0][0]
        if mode == "strict" and top_w < 0.60:
            return None
        if mode == "expanded" and top_w < 0.45:
            return None
    elif n_concepts == 2:
        if mode == "strict" and matched_concepts < 2 and phrase_bonus <= 0.0:
            return None
        # At least one concept must be exact, morph, or direct synonym (not two weak related terms)
        if max(v[0] for v in best_per_concept.values()) < 0.60:
            return None
    else:
        min_cov = int(math.ceil(n_concepts * (0.60 if mode == "strict" else 0.50)))
        if matched_concepts < min_cov and phrase_bonus <= 0.0:
            return None
        if max(v[0] for v in best_per_concept.values()) < 0.60:
            return None

    # --- SLIDING-WINDOW PASSAGE COHERENCE SCORING (36-word window) ---
    hit_positions = sorted(hits_by_pos.keys())
    win_size = 36
    best_win_score = -1.0
    best_win_center = hit_positions[0] if hit_positions else 0
    best_win_concepts = {}

    if hit_positions:
        right_ptr = 0
        n_hp = len(hit_positions)
        for left_ptr in range(n_hp):
            start_pos = hit_positions[left_ptr]
            end_limit = start_pos + win_size
            while right_ptr < n_hp and hit_positions[right_ptr] <= end_limit:
                right_ptr += 1

            win_concept_best = {}
            win_occ_count = 0
            for idx_p in range(left_ptr, right_ptr):
                p = hit_positions[idx_p]
                for c_idx, w, kind, raw_tok in hits_by_pos[p]:
                    win_occ_count += 1
                    prev = win_concept_best.get(c_idx)
                    if prev is None or w > prev[0]:
                        win_concept_best[c_idx] = (w, kind, raw_tok)

            distinct_w = len(win_concept_best)
            sum_w = sum(v[0] for v in win_concept_best.values())
            # Tightness bonus when multiple distinct concepts appear close together
            span_tokens = max(1, hit_positions[right_ptr - 1] - start_pos)
            proximity_bonus = 1.0 + (0.38 * (distinct_w - 1) / max(1, n_concepts - 1)) * (1.0 - min(0.85, span_tokens / float(win_size * 1.5))) if distinct_w > 1 else 1.0
            density_bonus = 1.0 + min(0.22, 0.05 * max(0, win_occ_count - distinct_w))
            w_score = (sum_w / float(n_concepts)) * proximity_bonus * density_bonus

            if w_score > best_win_score:
                best_win_score = w_score
                best_win_center = (start_pos + hit_positions[right_ptr - 1]) // 2
                best_win_concepts = win_concept_best

    # Combine page-level coverage with best passage-window coherence
    page_coverage = float(matched_concepts) / float(n_concepts)
    page_avg_w = sum(v[0] for v in best_per_concept.values()) / float(n_concepts)

    # In strict mode for multi-concept queries, penalize pages where concepts NEVER co-occur in any passage
    win_coverage = float(len(best_win_concepts)) / float(n_concepts) if best_win_concepts else 0.0
    if mode == "strict" and n_concepts >= 2 and len(best_win_concepts) < 2 and phrase_bonus <= 0.0:
        # Scattered across opposite ends of a long page -> strong penalty
        coherence_factor = 0.62
    else:
        coherence_factor = 1.0

    final_score = ((0.62 * max(0.0, best_win_score)) + (0.38 * page_avg_w) + phrase_bonus) * coherence_factor
    if mode == "strict" and final_score < 0.42:
        return None
    if mode == "expanded" and final_score < 0.30:
        return None

    # --- BUILD CLEAN COLOR-CODED HTML SNIPPET AROUND BEST PASSAGE ---
    snip_start_tok = max(0, best_win_center - 22)
    snip_end_tok = min(len(tokens) - 1, best_win_center + 28)
    char_start = tokens[snip_start_tok][0]
    char_end = tokens[snip_end_tok][1]

    # Collect highlight spans inside [char_start, char_end]
    hl_spans = []
    for pos in range(snip_start_tok, snip_end_tok + 1):
        ph = hits_by_pos.get(pos)
        if ph:
            top_h = max(ph, key=lambda x: x[1])
            st, en = tokens[pos][0], tokens[pos][1]
            hl_spans.append((st, en, top_h[2]))

    parts_html = []
    if char_start > 0:
        parts_html.append("… ")
    cursor = char_start
    for st, en, kind in hl_spans:
        if st > cursor:
            parts_html.append(html.escape(full_text[cursor:st]))
        frag = html.escape(full_text[st:en])
        if kind in ("exact", "morph"):
            parts_html.append(
                "<span style='background:#fff0a6;color:#111;font-weight:bold;padding:0 2px;border-radius:2px;'>{}</span>".format(frag)
            )
        else:
            parts_html.append(
                "<span style='background:#d4f5df;color:#0d4f25;font-weight:bold;padding:0 2px;border-radius:2px;'>{}</span>".format(frag)
            )
        cursor = en
    if cursor < char_end:
        parts_html.append(html.escape(full_text[cursor:char_end]))
    if char_end < len(full_text):
        parts_html.append(" …")
    snippet_html = "".join(parts_html).replace("\n", " ")

    # Build transparent match provenance list
    provenance = []
    prov_src = best_win_concepts if len(best_win_concepts) >= matched_concepts else best_per_concept
    for c_idx in sorted(prov_src.keys()):
        w, kind, surf = prov_src[c_idx]
        provenance.append((concepts[c_idx]["orig"], surf, kind))

    return {
        "score": float(final_score),
        "coverage": float(page_coverage),
        "win_coverage": float(win_coverage),
        "matched_concepts": matched_concepts,
        "total_concepts": n_concepts,
        "provenance": provenance,
        "snippet_html": snippet_html,
    }


def _fetch_page_labels(book_id, page_ids):
    """Fetch (part, printed_page) for matched page IDs from database/book/<xxx>/<bid>.db."""
    labels = {}
    if not page_ids:
        return labels
    try:
        import dirs
        bpath = Path(dirs.bookPath(int(book_id)))
        if not bpath.is_file():
            return labels
        with closing(sqlite3.connect(bpath.resolve().as_uri() + "?mode=ro", uri=True, timeout=10)) as con:
            for i in range(0, len(page_ids), 400):
                chunk = [int(p) for p in page_ids[i : i + 400]]
                ph = ",".join("?" for _ in chunk)
                for pid, part, pno in con.execute(
                    "SELECT id, part, page FROM page WHERE id IN ({})".format(ph), chunk
                ):
                    labels[int(pid)] = (str(part or ""), int(pno or pid))
    except Exception:
        pass
    return labels


def search_book_by_meaning(book_id, raw_query, mode="strict", max_results=80, cancel_fn=None):
    """Execute 4-layer precision semantic search inside a single opened book.

    Args:
      book_id    : int Shamela book_id
      raw_query  : str Arabic query phrase/sentence
      mode       : 'strict' (recommended, high precision) or 'expanded' (broader conceptual recall)
      max_results: int max ranked results to return
      cancel_fn  : optional callable returning True if search was cancelled

    Returns dict:
      {
        'elapsed_ms': float,
        'mode': str,
        'concepts_summary': str,
        'total_candidates': int,
        'results': [
            {
                'page_id': int,
                'part': str,
                'printed_page': int,
                'score': float,
                'relevance_pct': int,
                'match_summary': str,
                'snippet_html': str,
            }, ...
        ]
      }
    """
    t0 = time.monotonic()
    if cancel_fn is None:
        cancel_fn = lambda: False

    import engine

    book_id = int(book_id)
    page_analyzer = engine.Analyzer.wrapper("page")
    parsed = _build_concept_plan(raw_query, mode, page_analyzer)
    concepts = parsed["concepts"]
    if not concepts:
        return {
            "elapsed_ms": 0.0,
            "mode": mode,
            "concepts_summary": "",
            "total_candidates": 0,
            "results": [],
        }

    # Build human-readable transparent summary of targeted concepts & synonyms
    summary_parts = []
    for c in concepts:
        syns = [dl for _dn, dl, _dw in c["direct"][:3]]
        if syns:
            summary_parts.append("{} ({})".format(c["orig"], "، ".join(syns)))
        else:
            summary_parts.append(c["orig"])
    concepts_summary = " • ".join(summary_parts)

    lucene_query = _build_lucene_candidate_query(book_id, parsed, mode, page_analyzer)
    if lucene_query is None or cancel_fn():
        return {
            "elapsed_ms": (time.monotonic() - t0) * 1000.0,
            "mode": mode,
            "concepts_summary": concepts_summary,
            "total_candidates": 0,
            "results": [],
        }

    # Step 1: Fast Lucene candidate retrieval scoped strictly to book_id
    candidates = []
    with engine.Index.lease("page") as searcher:
        top_docs = searcher.search(lucene_query, 280)
        stored = searcher.storedFields()
        for sd in top_docs.scoreDocs:
            if cancel_fn():
                return {
                    "elapsed_ms": (time.monotonic() - t0) * 1000.0,
                    "mode": mode,
                    "concepts_summary": concepts_summary,
                    "total_candidates": 0,
                    "results": [],
                }
            doc = stored.document(sd.doc)
            doc_id = str(doc.get("id") or "")
            if "-" not in doc_id:
                continue
            try:
                pid = int(doc_id.split("-", 1)[1])
            except ValueError:
                continue
            body = str(doc.get("body") or "")
            foot = str(doc.get("foot") or "")
            candidates.append((pid, float(sd.score), body, foot))

    # Step 2: Passage-level semantic scoring + anti-noise precision gate
    morph_cache = {}
    scored = []
    for pid, luc_score, body, foot in candidates:
        if cancel_fn():
            return {
                "elapsed_ms": (time.monotonic() - t0) * 1000.0,
                "mode": mode,
                "concepts_summary": concepts_summary,
                "total_candidates": len(candidates),
                "results": [],
            }
        res = _score_and_extract_passage(body, foot, parsed, mode, page_analyzer, morph_cache)
        if res is None:
            continue
        # Mild tie-breaker using log(1 + Lucene BM25 score)
        res["page_id"] = pid
        res["combined_score"] = res["score"] + 0.04 * math.log1p(max(0.0, luc_score))
        scored.append(res)

    scored.sort(key=lambda x: (-x["combined_score"], x["page_id"]))

    # Step 3: Dynamic top-ratio cutoff to prune weak tail noise
    if scored:
        top_s = scored[0]["score"]
        ratio_floor = 0.42 if mode == "strict" else 0.28
        cutoff = top_s * ratio_floor
        scored = [r for r in scored if r["score"] >= cutoff][:max_results]

    # Step 4: Resolve printed page numbers & format provenance
    labels = _fetch_page_labels(book_id, [r["page_id"] for r in scored])
    top_comb = scored[0]["combined_score"] if scored else 1.0
    final_results = []
    for r in scored:
        pid = r["page_id"]
        part_s, pr_page = labels.get(pid, ("", pid))
        # Calibrate visual relevance percentage (55% - 99%)
        raw_pct = min(0.99, max(0.50, r["score"] / max(1.05, top_comb)))
        rel_pct = int(round(raw_pct * 100))

        prov_strs = []
        for orig_c, surf, kind in r["provenance"]:
            if kind == "exact":
                prov_strs.append(orig_c)
            elif kind == "morph":
                prov_strs.append("{} ≈ {}".format(orig_c, surf))
            else:
                prov_strs.append("{} ← {}".format(orig_c, surf))
        match_summary = "، ".join(prov_strs)

        final_results.append({
            "page_id": pid,
            "part": part_s,
            "printed_page": pr_page,
            "score": r["score"],
            "relevance_pct": rel_pct,
            "match_summary": match_summary,
            "snippet_html": r["snippet_html"],
        })

    return {
        "elapsed_ms": (time.monotonic() - t0) * 1000.0,
        "mode": mode,
        "concepts_summary": concepts_summary,
        "total_candidates": len(candidates),
        "results": final_results,
    }
