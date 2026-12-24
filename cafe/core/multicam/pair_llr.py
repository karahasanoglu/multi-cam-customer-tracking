"""Etiketsiz ampirik log-olabilirlik oranı (LLR) ile kameralar arası kenar ağırlıkları."""
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from sklearn.isotonic import IsotonicRegression

STRONG_MIN = 8
STRONG_AGREE, STRONG_CONTRA, STRONG_MARGIN = .15, .1, .1
NEG_CONTRA, NEG_AGREE = .3, .01
L_GEO, L_APP = 6.0, 4.0
BETA_GEO, BETA_APP = 1.0, .65
GEO_HALF = 5          # birlikte kare; geometri kanıtının güveni n / (n + GEO_HALF)
BIAS = 2.5
PRIOR_RANGE = (-4.0, 2.0)
MIN_SAMPLES = 20      # bir modalitenin eğrisi için sınıf başına en az çift
EM_ROUNDS = 10        # eğrilerin bütün çiftler üzerinde yeniden kestirilmesi (0: yalnız kendiliğinden etiketler)
EM_MIN = 3            # EM'e giren çiftlerin en az birlikte kare sayısı


@dataclass(frozen=True)
class LlrConfig:
    strong_min: int = STRONG_MIN
    strong_agree: float = STRONG_AGREE
    strong_contra: float = STRONG_CONTRA
    strong_margin: float = STRONG_MARGIN
    neg_contra: float = NEG_CONTRA
    neg_agree: float = NEG_AGREE
    l_geo: float = L_GEO
    l_app: float = L_APP
    beta_geo: float = BETA_GEO
    beta_app: float = BETA_APP
    geo_half: float = GEO_HALF
    bias: float = BIAS
    prior_range: tuple = PRIOR_RANGE
    min_samples: int = MIN_SAMPLES
    em_rounds: int = EM_ROUNDS
    em_min: int = EM_MIN

    @classmethod
    def from_globals(cls):
        return cls(
            strong_min=STRONG_MIN, strong_agree=STRONG_AGREE, strong_contra=STRONG_CONTRA,
            strong_margin=STRONG_MARGIN, neg_contra=NEG_CONTRA, neg_agree=NEG_AGREE,
            l_geo=L_GEO, l_app=L_APP, beta_geo=BETA_GEO, beta_app=BETA_APP,
            geo_half=GEO_HALF, bias=BIAS, prior_range=PRIOR_RANGE,
            min_samples=MIN_SAMPLES, em_rounds=EM_ROUNDS, em_min=EM_MIN,
        )


def _iso_llr(x1, x0, clip, w1=None, w0=None):
    """Artan log-oran eğrisi (düğüm x'leri, log-oranlar): H1 örnekleri x1, H0 örnekleri x0 (isteğe bağlı yumuşak
    ağırlıklarla); iki sınıf eşit tartılır."""
    w1 = np.ones(len(x1)) if w1 is None else np.asarray(w1, float)
    w0 = np.ones(len(x0)) if w0 is None else np.asarray(w0, float)
    x = np.concatenate([x1, x0]).astype(float)
    y = np.concatenate([np.ones(len(x1)), np.zeros(len(x0))])
    w = np.concatenate([w1 / w1.sum(), w0 / w0.sum()])
    iso = IsotonicRegression(increasing=True, out_of_bounds="clip").fit(x, y, sample_weight=w)
    xs = iso.X_thresholds_
    e = 1 / (min(w1.sum(), w0.sum()) + 2)
    p = np.clip(iso.predict(xs), e, 1 - e)
    return xs, np.clip(np.log(p / (1 - p)), -clip, clip)


def self_labels(feats, cannot, cfg=None):
    """Kendiliğinden etiketli çiftler: (güçlü S, geometri H1, geometri H0, görünüş H1, görünüş H0), her biri düğüm
    çiftleri kümesi (sıralı anahtarlar)."""
    cfg = LlrConfig.from_globals() if cfg is None else cfg
    best = defaultdict(list)
    for key, (f, n) in feats.items():
        a, b = key
        best[(a, b[0])].append((f[0], key))
        best[(b, a[0])].append((f[0], key))
    top = {}
    for k, v in best.items():
        v.sort(reverse=True)
        top[k] = (v[0][1], v[0][0] - (v[1][0] if len(v) > 1 else 0.0))
    strong = set()
    for key, (f, n) in feats.items():
        a, b = key
        if n < cfg.strong_min or f[0] < cfg.strong_agree or f[1] > cfg.strong_contra:
            continue
        if all(top[(x, y[0])][0] == key and top[(x, y[0])][1] >= cfg.strong_margin for x, y in ((a, b), (b, a))):
            strong.add(key)
    partners = defaultdict(set)
    for a, b in strong:
        partners[a].add(b); partners[b].add(a)
    banned = defaultdict(set)
    for a, b in cannot:
        banned[a].add(b); banned[b].add(a)
    order = lambda x, y: (x, y) if x < y else (y, x)
    geo1, geo0 = set(), set()
    for c, ps in partners.items():
        ps = sorted(ps)
        for i, a in enumerate(ps):
            for b in ps[i + 1:]:
                if a[0] != b[0] and order(a, b) in feats:
                    geo1.add(order(a, b))
        for a in ps:
            for d in banned[c]:
                if d[0] != a[0] and order(a, d) in feats:
                    geo0.add(order(a, d))
    geo0 -= geo1
    direct0 = {k for k, (f, n) in feats.items()
               if n >= cfg.strong_min and f[1] >= cfg.neg_contra and f[0] <= cfg.neg_agree}
    app1 = (strong | geo1) - geo0
    app0 = (geo0 | direct0) - app1
    return strong, geo1, geo0, app1, app0


def fit(feats, frames, cannot, cfg=None):
    """feats: tracklet_ids.pair_features çıktısı {(a, b): ([uyum, çelişki, cos, cos yok, log n], n)}; frames: {düğüm:
    kareler}; cannot: aynı kamerada birlikte görülen düğüm çiftleri. Dönüş: ağırlık hesabı için model sözlüğü."""
    cfg = LlrConfig.from_globals() if cfg is None else cfg
    strong, geo1, geo0, app1, app0 = self_labels(feats, cannot, cfg)
    model = dict(kind="llr", samples=dict(strong=len(strong), geo_same=len(geo1), geo_diff=len(geo0),
                                          app_same=0, app_diff=0), geo=None, app=None,
                 strong=strong, _cfg=cfg)
    if len(geo1) < cfg.min_samples:
        geo1 = geo1 | strong
        model["samples"]["geo_same_with_strong"] = len(geo1)
    if len(geo1) >= cfg.min_samples and len(geo0) >= cfg.min_samples:
        model["geo"] = _iso_llr([feats[k][0][0] - feats[k][0][1] for k in geo1],
                                [feats[k][0][0] - feats[k][0][1] for k in geo0], cfg.l_geo)
    c1 = [feats[k][0][2] for k in app1 if not feats[k][0][3]]
    c0 = [feats[k][0][2] for k in app0 if not feats[k][0][3]]
    model["samples"].update(app_same=len(c1), app_diff=len(c0))
    if len(c1) >= cfg.min_samples and len(c0) >= cfg.min_samples:
        model["app"] = _iso_llr(c1, c0, cfg.l_app)
    counts = defaultdict(int)
    for node, fs in frames.items():
        for f in fs:
            counts[(node[0], f)] += 1
    model["counts"] = counts
    model["frames"] = frames
    if model["geo"] is not None and model["app"] is not None and cfg.em_rounds > 0:
        _em(model, feats, geo0, cfg)
    return model


def _em(model, feats, negatives, cfg=None):
    """Kendiliğinden etiketler yalnız başlangıç: seçilen aynı-kişi çiftleri kolay (örtülmemiş, geometrisi belirgin)
    çiftlerdir ve eğrileri yanlı yapar (belirsiz geometrili gerçek eşler fazla cezalanır)."""
    cfg = model.get("_cfg") or LlrConfig.from_globals() if cfg is None else cfg
    keys = [k for k, (f, n) in feats.items() if n >= cfg.em_min]
    if not keys or cfg.em_rounds <= 0:
        return
    F = np.array([feats[k][0] for k in keys])
    n = np.array([feats[k][1] for k in keys], float)
    fixed = np.array([k in negatives for k in keys])
    has = F[:, 3] == 0
    s, cos = F[:, 0] - F[:, 1], F[:, 2]
    for _ in range(cfg.em_rounds):
        logit = np.array([weight(model, k, f, m, cfg) for k, f, m in zip(keys, F, n)])
        r = 1 / (1 + np.exp(-np.clip(logit, -30, 30)))
        r[fixed] = 0.0
        model["geo"] = _iso_llr(s, s, cfg.l_geo, r, 1 - r)
        if has.any():
            model["app"] = _iso_llr(cos[has], cos[has], cfg.l_app, r[has], 1 - r[has])
    model["samples"]["em_same"] = round(float(r.sum()), 1)


def _crowd(model, a, b):
    common = model["frames"].get(a, set()) & model["frames"].get(b, set())
    if not common:
        return 1.0
    counts = model["counts"]
    ka = np.mean([counts[(a[0], f)] for f in common])
    kb = np.mean([counts[(b[0], f)] for f in common])
    return max(ka, kb)


def weight(model, key, f, n, cfg=None):
    """Bir düğüm çiftinin kenar ağırlığı (log-oran)."""
    cfg = model.get("_cfg") or LlrConfig.from_globals() if cfg is None else cfg
    a, b = key
    k = _crowd(model, a, b)
    prior = np.log(1.0 / (k - 1)) if k > 1 else cfg.prior_range[1]
    w = cfg.bias + float(np.clip(prior, *cfg.prior_range))
    if model["geo"] is not None:
        x, y = model["geo"]
        w += cfg.beta_geo * n / (n + cfg.geo_half) * float(np.interp(f[0] - f[1], x, y))
    if model["app"] is not None and not f[3]:
        x, y = model["app"]
        w += cfg.beta_app * float(np.interp(f[2], x, y))
    return w


def summary(model):
    """run.json için okunur özet."""
    out = dict(samples=model["samples"])
    for name in ("geo", "app"):
        if model[name] is not None:
            x, y = model[name]
            out[f"{name}_llr"] = [[round(float(a), 3), round(float(b), 2)] for a, b in zip(x, y)]
    return out
