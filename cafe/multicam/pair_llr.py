"""Etiketsiz ampirik log-olabilirlik oranı (LLR) ile kameralar arası kenar ağırlıkları.

Kenar ağırlığı, iki düğümün (yerel iz parçası) aynı kişi olma log-oranıdır; kümeleme (GAEC) bunların küme içi
toplamını büyütür. Lojistik model (cafe/multicam/pair_model.json) bu oranı kameralar arası GT'den öğreniyordu; burada her
kesit, kendi verisinden ve hiçbir etiket görmeden (ARCHITECTURE_PLAN §4.1) şu ayrıştırmayla tartılır:

    w(a, b) = BIAS + önsel(k) + BETA_GEO · n / (n + GEO_HALF) · LLR_geo(uyum - çelişki) + BETA_APP · LLR_app(cos)

- önsel(k): iki kameranın birlikte görüldüğü karelerde öbür kamerada ortalama k kişi varken rastgele bir çiftin aynı
  kişi olma log-oranı, log(1 / (k - 1)).
- LLR_geo ve LLR_app: kendiliğinden etiketli aynı (H1) ve farklı (H0) çiftlerden, sınıflar eşit tartılarak artan
  izotonik regresyonla kestirilen log-oran eğrileri; uçlar ±L ile kırpılır. Geometri puanı uyum oranı eksi çelişki
  oranıdır (oranlar birlikte görülen karelere göre, görünürlük ağırlıklı); görünüş puanı temiz ReID ortalamalarının
  kosinüsü.
- Gözlenmeyen modalite (temiz ReID'i olmayan düğüm) tam 0 katkı verir.

Kendiliğinden etiketli çiftler (bir modalitenin eğrisi o modaliteyle seçilmemiş çiftlerden öğrenilir):
- Güçlü eşleşme S: en az STRONG_MIN kare birlikte, uyum >= STRONG_AGREE, çelişki <= STRONG_CONTRA ve iki yönde de öbür
  kameradaki en iyi aday (ikinciden STRONG_MARGIN farkla).
- Geometri H1: aynı düğümle (c) güçlü eşleşen iki düğüm (a ~ c ~ b, a ile b farklı kameralarda); a-b'nin kendi uyumu
  seçimde kullanılmadı. Az ise S de eklenir (iyimser). Geometri H0: a ~ c güçlü ve d, c ile aynı kamerada birlikte
  görülüyor (aynı kişi olamaz) -> a ile d farklı kişi.
- Görünüş H1: S ve geometri H1 çiftleri; görünüş H0: geometri H0 çiftleri ve doğrudan geometrik çelişenler (çelişki
  >= NEG_CONTRA, uyum <= NEG_AGREE). Görünüş seçimde hiç kullanılmaz.
"""
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from sklearn.isotonic import IsotonicRegression

# Uyum oranı görünürlük ağırlıklı ve belirsiz uyumlar bölündüğü için küçüktür: D_s01'de aynı kişi çiftlerinin medyanı
# 0,11, farklı kişilerinkinin %90'ı 0,002'nin altında.
STRONG_MIN = 8
STRONG_AGREE, STRONG_CONTRA, STRONG_MARGIN = .15, .1, .1
NEG_CONTRA, NEG_AGREE = .3, .01
L_GEO, L_APP = 6.0, 4.0
BETA_GEO, BETA_APP = 1.0, .65
GEO_HALF = 5          # birlikte kare; geometri kanıtının güveni n / (n + GEO_HALF)
# Önsel log(1 / (k - 1)) kişi başına kamera başına tek düğüm varsayar; izler bölündüğü için bir kişinin öbür kamerada
# aynı anda birden çok düğümü olur ve gerçek önsel daha yüksektir. BIAS bunu düzeltir: D_s01+D_s02'de 2,25-3,0 arası
# düz bir tepe (kameralar arası IDF1 0,962); ortası seçildi. D_s03 ayarda kullanılmadı.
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
    ağırlıklarla); iki sınıf eşit tartılır. Olasılık [e, 1 - e] aralığına çekilir (e = 1 / (küçük sınıfın etkin örnek
    sayısı + 2)): az örnekle sonsuz güven olmaz."""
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
    best = defaultdict(list)      # (düğüm, öbür kamera) -> [(uyum, anahtar)]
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
        # Geçişli eş az (az kişi ya da kısa kesit): güçlü eşleşmelerin kendisi de alınır; bu çiftlerin uyumu seçimde
        # kullanıldığı için eğri iyimserdir.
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
    çiftlerdir ve eğrileri yanlı yapar (belirsiz geometrili gerçek eşler fazla cezalanır). Bütün çiftler iki bileşenli
    karışım sayılır; her turda çiftin aynı kişi olma sonsal olasılığı (önsel + iki modalite) hesaplanır ve eğriler bu
    yumuşak etiketlerle yeniden kestirilir. Kesin farklı (geçişli negatif) çiftlerin olasılığı 0'da tutulur."""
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
