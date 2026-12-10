"""Feature pipelines for the three experimental configurations.

A  tabular  – student/assignment context only (no essay text)
B  text     – features derived from the essay text only
C  combined – A + B

Everything that learns from data (imputers, scalers, encoders, vocabularies,
IDF weights, winsorising quantiles) lives inside one ColumnTransformer that
is fitted on training folds only, so cross-validation and the held-out test
set never leak into preprocessing. The exact same fitted object is pickled
with the model and reused at inference time.
"""
from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from scorepred.config import get_path, load_config
from scorepred.nlp.embeddings import SentenceEmbedder
from scorepred.nlp.linguistic_features import LinguisticFeatures, Winsorizer
from scorepred.nlp.text_cleaning import LemmaTokenizer, normalize_lower, normalize_text

TEXT_REPRESENTATIONS = ("bow", "tfidf", "tfidf_lemma", "ling", "embed")
SPARSE_REPRESENTATIONS = {"bow", "tfidf", "tfidf_lemma"}


def embedding_cache_path() -> str:
    cfg = load_config()["text"]["embeddings"]
    slug = cfg["model_name"].split("/")[-1]
    return str(get_path("cache_dir") / f"emb_{slug}_c{cfg['chunk_words']}.npz")


def make_embedder(use_cache: bool = True) -> SentenceEmbedder:
    cfg = load_config()["text"]["embeddings"]
    return SentenceEmbedder(model_name=cfg["model_name"], chunk_words=cfg["chunk_words"],
                            batch_size=cfg["batch_size"], device=cfg.get("device", "auto"),
                            cache_path=embedding_cache_path() if use_cache else None)


def _text_transformer(kind: str):
    tcfg = load_config()["text"]
    if kind == "bow":
        return CountVectorizer(preprocessor=normalize_lower,
                               min_df=tcfg["bow"]["min_df"], max_features=tcfg["bow"]["max_features"])
    if kind == "tfidf":
        c = tcfg["tfidf"]
        return TfidfVectorizer(preprocessor=normalize_lower, ngram_range=tuple(c["ngram_range"]),
                               min_df=c["min_df"], max_df=c["max_df"], max_features=c["max_features"],
                               sublinear_tf=c["sublinear_tf"])
    if kind == "tfidf_lemma":
        c = tcfg["tfidf"]
        return TfidfVectorizer(preprocessor=normalize_text, tokenizer=LemmaTokenizer(), token_pattern=None,
                               lowercase=False, ngram_range=tuple(c["ngram_range"]), min_df=c["min_df"],
                               max_df=c["max_df"], max_features=c["max_features"], sublinear_tf=c["sublinear_tf"])
    if kind == "ling":
        return Pipeline([("extract", LinguisticFeatures()), ("winsor", Winsorizer()),
                         ("scale", StandardScaler())])
    if kind == "embed":
        return make_embedder()
    raise ValueError(f"unknown text representation {kind!r}; choose from {TEXT_REPRESENTATIONS}")


def build_preprocessor(tabular: bool = True, text: tuple[str, ...] | list[str] = (),
                       dense: bool = False) -> ColumnTransformer:
    cfg = load_config()
    if not tabular and not text:
        raise ValueError("need at least one feature block")
    if dense and SPARSE_REPRESENTATIONS & set(text):
        raise ValueError("sparse text representations cannot be used with dense-only models")
    blocks = []
    if tabular:
        blocks.append(("num", Pipeline([
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
            ("scale", StandardScaler())]), cfg["features"]["numeric"]))
        blocks.append(("cat", Pipeline([
            ("impute", SimpleImputer(strategy="constant", fill_value="Missing")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=not dense))]),
            cfg["features"]["categorical"]))
    for kind in text:
        blocks.append((kind, _text_transformer(kind), cfg["text_column"]))
    return ColumnTransformer(blocks, remainder="drop", sparse_threshold=0.0 if dense else 0.3,
                             verbose_feature_names_out=True)


def input_columns() -> list[str]:
    cfg = load_config()
    return cfg["features"]["numeric"] + cfg["features"]["categorical"] + [cfg["text_column"]]


def strip_cache_paths(estimator) -> None:
    """Prepare a fitted pipeline for serialisation.

    * removes machine-specific cache paths;
    * deletes vectorisers' ``stop_words_`` attribute (the list of rare terms
      pruned by min_df/max_features). scikit-learn documents it as
      introspection-only and safe to delete; dropping it keeps the pickle
      small and avoids shipping rare corpus tokens.
    """
    params = estimator.get_params(deep=True)
    estimator.set_params(**{k: None for k in params if k.endswith("cache_path")})
    # get_params only reaches the *unfitted* templates; a fitted ColumnTransformer
    # runs separate fitted copies (``transformers_``), so walk every sub-object.
    for obj in _iter_components(estimator):
        if hasattr(obj, "cache_path"):
            obj.cache_path = None
        if hasattr(obj, "stop_words_"):
            delattr(obj, "stop_words_")


def _iter_components(obj, _seen=None):
    """Yield ``obj`` and every estimator/transformer nested inside it (fitted or not)."""
    _seen = set() if _seen is None else _seen
    if id(obj) in _seen:
        return
    _seen.add(id(obj))
    if isinstance(obj, (list, tuple)):
        for item in obj:
            yield from _iter_components(item, _seen)
        return
    if not hasattr(obj, "get_params"):
        return
    yield obj
    for attr in ("steps", "transformers", "transformers_", "transformer_list", "named_steps"):
        sub = getattr(obj, attr, None)
        if isinstance(sub, dict):
            sub = list(sub.values())
        if sub is not None:
            yield from _iter_components(sub, _seen)
