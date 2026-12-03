"""Transliteration (CDLI C-ATF) -> sign names and Unicode cuneiform, sign by sign.

Each sign of an ATF line is looked up, in this order:
  1. the CDLI value -> sign list `data/OSL_vs_CDLI_signlist - proposed_signlist.csv` (cdli_value -> SignName and
     cdli_sign; a sign containing an unencoded part, e.g. '𒁁.X', gives the name only);
  2. eBL's value -> sign-name table (data/ebl/signs_snippets_metadata.json: the most common sign for each value over
     all scripts), the name turned into Unicode by its character name (CUNEIFORM SIGN ..., with @g = GUNU,
     @s = SHESHIG, @t = TENU, × = TIMES, & = OVER, % = CROSSING, . inside parentheses = PLUS);
  3. sign names written as such (KA, |KA×A|, |SZU.AN|): the list's SignName column, then the character names.
Numerals n(unit): the list's entries (e.g. 1(ban2)), then the Unicode numeric signs (CUNEIFORM NUMERIC SIGN SIX U),
the sign itself for one (1(disz) = DIŠ), and MIN, U U, U U U for 2(disz), 2(u), 3(u); their name is n(UNIT).

Values are compared in one ASCII form: š -> sz, ŋ/ĝ -> j, ṣ -> s,, ṭ -> t,, ḫ -> h, subscript digits -> digits, ₓ -> x,
lowercase. Sign names are written in one style: uppercase with Š, Ŋ, Ṣ, Ṭ, Ḫ and subscript indices (LI, ŠE, KU₅,
|UD×(U.U.U)|). Output keeps the line's words: Unicode signs of a word written together, names joined by '-', words
separated by a space; determinatives ({d}, {ki}) are signs. Unread signs stay 'x' (name X), gaps '…'. A sign that
cannot be converted stays in transliteration in the Unicode column (its name too, if unknown) and is listed in
`unicode_unmapped`; Akkadian written out as whole words in some editions (aweluti, mahar) cannot be split into signs.

    python -m line_segmentation.report.atf_unicode --export tablet_data/exports/cdli_priority_lines   # add the columns
    python -m line_segmentation.report.atf_unicode --text "6(u) 8(disz) _udu-nim-ma_"
"""
import argparse
import collections
import csv
import functools
import json
import os
import re
import unicodedata

SIGNLIST = 'data/OSL_vs_CDLI_signlist - proposed_signlist.csv'
EBL_SNIPPETS = 'data/ebl/signs_snippets_metadata.json'
SUB = str.maketrans('₀₁₂₃₄₅₆₇₈₉ₓ', '0123456789x')
TO_SUB = str.maketrans('0123456789', '₀₁₂₃₄₅₆₇₈₉')
NUM_WORD = ['', 'ONE', 'TWO', 'THREE', 'FOUR', 'FIVE', 'SIX', 'SEVEN', 'EIGHT', 'NINE']
UNIT_NAME = {'disz': 'DISH', 'u': 'U', 'asz': 'ASH', 'gesz2': 'GESH2', "gesz'u": 'GESHU', 'geszu': 'GESHU',
             'szar2': 'SHAR2', "szar'u": 'SHARU', 'buru': 'BURU', 'ban2': 'BAN2', 'barig': 'BARIGE', 'bur3': 'BUR3'}
SPECIAL_NUM = {(2, 'disz'): 'MIN', (2, 'u'): 'U U', (3, 'u'): 'U U U'}
MODIFIER = {'G': 'GUNU', 'S': 'SHESHIG', 'T': 'TENU', 'N': 'NUTILLU', 'V': 'VARIANT'}
FLAGS = r'[\[\]⸢⸣_#!?*<>«»]'


def key(v):
    """One ASCII form for values and names from CDLI, eBL and the sign list."""
    v = v.translate(SUB)
    for a, b in (('š', 'sz'), ('Š', 'SZ'), ('ŋ', 'j'), ('Ŋ', 'J'), ('ĝ', 'j'), ('Ĝ', 'J'), ('ṣ', 's,'), ('Ṣ', 'S,'),
                 ('ṭ', 't,'), ('Ṭ', 'T,'), ('ḫ', 'h'), ('Ḫ', 'H')):
        v = v.replace(a, b)
    return v.lower()


def pretty(name):
    """Sign name in one style: KU₅, ŠE, ḪA@g, |UD×(U.U.U)|; numerals 6(U)."""
    n = key(name).upper()
    for a, b in (('SZ', 'Š'), ('S,', 'Ṣ'), ('T,', 'Ṭ'), ('J', 'Ŋ'), ('H', 'Ḫ')):
        n = n.replace(a, b)
    n = re.sub(r'@([A-Z])', lambda m: '@' + m.group(1).lower(), n)
    return re.sub(r'(?<=[A-ZŠŊṢṬḪ])(\d+)', lambda m: m.group(1).translate(TO_SUB), n)


def is_cuneiform(s):
    return bool(s) and all(0x12000 <= ord(c) <= 0x1254F for c in s)


@functools.lru_cache(maxsize=None)
def name_to_unicode(name):
    """Sign name (KA, GA₂, DUN₃@g, |KA×A|, |SZU.AN|, |UD×(U.U.U)|) -> Unicode, or None."""
    n = key(name).upper().strip('|')
    n = n.replace('SZ', 'SH').replace('S,', 'S').replace('T,', 'T').replace('J', 'NG')
    n = re.sub(r'\(([^()]*)\)', lambda m: m.group(1).replace('.', ' PLUS '), n)

    def one(part):
        p = re.sub(r'@([A-Z])', lambda m: ' ' + MODIFIER.get(m.group(1), m.group(1)), part)
        p = re.sub(r'\s+', ' ', p.replace('×', ' TIMES ').replace('&', ' OVER ').replace('%', ' CROSSING ')
                   .replace('+', ' PLUS ')).strip()
        for cand in (p, p.replace('NG', 'G')):
            try:
                return unicodedata.lookup('CUNEIFORM SIGN ' + cand)
            except KeyError:
                pass
        return None

    whole = one(n.replace('.', ' '))
    if whole:
        return whole
    parts = [one(p) for p in n.split('.')]
    return ''.join(parts) if parts and all(parts) else None


@functools.lru_cache(maxsize=None)
def tables():
    """value key -> (name, unicode or None) from the sign list; name key -> unicode; value key -> eBL name."""
    vals, names = {}, {}
    if os.path.exists(SIGNLIST):
        for r in csv.DictReader(open(SIGNLIST, encoding='utf-8')):
            s = r['cdli_sign'].strip()
            u = s if is_cuneiform(s) else None
            vals.setdefault(key(r['cdli_value']), (r['SignName'].strip(), u))
            if u:
                names.setdefault(key(r['SignName']).strip('|'), u)
    ebl = {}
    if os.path.exists(EBL_SNIPPETS):
        c = collections.defaultdict(collections.Counter)
        for x in json.load(open(EBL_SNIPPETS, encoding='utf-8')):
            nm = x.get('signName') or ''
            if x.get('value') and nm and not nm.startswith('['):
                c[key(x['value'])][nm] += 1
        for v, cn in c.items():
            ranked = [nm for nm, _ in cn.most_common()]
            ebl[v] = next(((nm, name_to_unicode(nm)) for nm in ranked if name_to_unicode(nm)), (ranked[0], None))
    return vals, names, ebl


def numeral(n, unit):
    """(name, unicode or None) of n(unit)."""
    vals, _, _ = tables()
    u = key(unit)
    name = f'{n}({pretty(unit)})'
    k = f'{n}({u})'
    if k in vals and vals[k][1]:
        return name, vals[k][1]
    if not n.isdigit():
        return name, None
    n = int(n)
    if (n, u) in SPECIAL_NUM:
        return name, name_to_unicode(SPECIAL_NUM[(n, u)])
    nm = UNIT_NAME.get(u)
    if nm and 1 <= n <= 9:
        try:
            return name, unicodedata.lookup(f'CUNEIFORM NUMERIC SIGN {NUM_WORD[n]} {nm}')
        except KeyError:
            pass
        if n == 1:
            return name, name_to_unicode(nm)
    return name, None


def sign(tok):
    """One ATF sign token -> (sign name or None, unicode or None)."""
    vals, names, ebl = tables()
    m = re.match(r"^(\d+|n)\(([^()]+)\)$", tok)
    if m:
        return numeral(m.group(1), m.group(2))
    m = re.match(r"^([^()|]+)\((.+)\)$", tok)                 # value(SIGN): the sign name decides
    if m:
        nm, u = sign(m.group(2))
        return (nm, u) if u else sign(m.group(1))
    k = key(tok)
    if tok.startswith('|') and re.search(r'[a-z]', tok):            # |i+na|: values written as one compound
        parts = [sign(p) for p in re.split(r'[+.]', tok.strip('|')) if p]
        if parts and all(u for _, u in parts):
            return '|' + '+'.join(nm for nm, _ in parts) + '|', ''.join(u for _, u in parts)
    if tok.startswith('|') or (tok[:1].isupper() and tok.upper() == tok):  # written as a sign name
        u = names.get(k.strip('|')) or name_to_unicode(tok)
        if not u and k in vals:
            return pretty(vals[k][0]), vals[k][1]
        if not u and not tok.startswith('|') and k in ebl and ebl[k][1]:   # a value in capitals (UDU)
            return pretty(ebl[k][0]), ebl[k][1]
        return pretty(tok), u
    if k in vals:
        nm, u = vals[k]
        if not u and k in ebl and ebl[k][1]:
            u = ebl[k][1]
        return pretty(nm), u
    if k in ebl:
        nm, u = ebl[k]
        return pretty(nm), u
    return None, None


def split_word(w):
    """ATF word -> sign tokens (determinatives separate; |A.B| compounds and n(x) numerals kept whole)."""
    out = []
    for part in re.split(r'(\{[^}]*\})', w):
        if not part:
            continue
        if part.startswith('{'):
            out += [t for t in re.split(r'[-.]', part.strip('{}').lstrip('+')) if t]
            continue
        buf, depth, bar = '', 0, False
        for ch in part:
            if ch == '|':
                bar = not bar
            elif ch == '(':
                depth += 1
            elif ch == ')':
                depth -= 1
            if ch in '-.:+' and depth == 0 and not bar:
                if buf:
                    out.append(buf)
                buf = ''
            else:
                buf += ch
        if buf:
            out.append(buf)
    return out


def atf_convert(text):
    """ATF line text (no line number) -> (unicode string, sign-name string, [unconverted tokens], number of signs)."""
    t = re.sub(r'\$.*$', '', text)
    t = re.sub(r'\([^()]*\.\.\.[^()]*\)', ' … ', t)
    t = t.replace('...', ' … ')
    t = re.sub(FLAGS, '', t)
    uni, nam, missing, n = [], [], [], 0
    for w in t.split():
        if w == '…':
            uni.append('…'); nam.append('…'); continue
        us, ns = [], []
        for tok in split_word(w):
            tok = tok.strip()
            if not tok:
                continue
            n += 1
            if key(tok) in ('x', 'n') or re.fullmatch(r'x+', key(tok)):
                us += ['x'] * len(key(tok)); ns += ['X'] * len(key(tok)); continue
            nm, u = sign(tok)
            us.append(u or tok); ns.append(nm or tok)
            if not u:
                missing.append(tok)
        if us:
            uni.append(''.join(us) if all(is_cuneiform(s) or s == 'x' for s in us) else '-'.join(us))
            nam.append('-'.join(ns))
    return ' '.join(uni), ' '.join(nam), missing, n


def atf_to_unicode(text):
    u, _, miss, _ = atf_convert(text)
    return u, miss


NEW_COLS = ('sign_names', 'atf_unicode', 'unicode_unmapped')


def add_columns(path, text_col='atf_text'):
    """Add sign_names, atf_unicode and unicode_unmapped after text_col in a CSV, in place.
    Returns (lines, signs, unconverted) or None when the CSV has no text_col."""
    rows = list(csv.DictReader(open(path, encoding='utf-8')))
    if not rows or text_col not in rows[0]:
        return None
    fields = [f for f in rows[0] if f not in NEW_COLS]
    i = fields.index(text_col) + 1
    fields = fields[:i] + list(NEW_COLS) + fields[i:]
    n_sign = n_miss = 0
    for r in rows:
        u, nm, miss, n = atf_convert(r[text_col] or '')
        r['sign_names'] = nm; r['atf_unicode'] = u; r['unicode_unmapped'] = ' '.join(miss)
        n_sign += n; n_miss += len(miss)
    tmp = path + '.tmp'
    with open(tmp, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
    os.replace(tmp, path)
    return len(rows), n_sign, n_miss


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--export', help='export folder: adds the columns to crops_atf.csv and lines.csv')
    ap.add_argument('--text', help='convert one ATF line and print it')
    a = ap.parse_args()
    if a.text:
        u, nm, miss, _ = atf_convert(a.text); print(u); print(nm); print('unconverted:', miss)
    if a.export:
        for fn in ('crops_atf.csv', 'lines.csv'):
            res = add_columns(os.path.join(a.export, fn))
            if res:
                n, s, m = res
                print(f'{fn}: {n} lines, {s} signs, {m} not converted to Unicode ({1 - m / max(1, s):.1%} converted)')


if __name__ == '__main__':
    main()
