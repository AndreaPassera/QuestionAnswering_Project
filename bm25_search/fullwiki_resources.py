import json
import logging
import os
import pathlib
import pickle
import shlex
import subprocess
import sys
import urllib.request
import zipfile

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from utils.corpus_store import build_sqlite_and_pyserini_from_beir_jsonl

try:
    from beir import LoggingHandler
except ImportError:  # pragma: no cover - optional dependency for cleaner logs
    LoggingHandler = logging.StreamHandler

logging.basicConfig(
    format="%(asctime)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    level=logging.INFO,
    handlers=[LoggingHandler()],
)

OFFICIAL_HOTPOTQA_URL = (
    "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/hotpotqa.zip"
)


def download_official_fullwiki_dir(datasets_dir):
    """Download and unzip the official BEIR HotpotQA archive, returning the extracted directory."""
    datasets_dir = pathlib.Path(datasets_dir)
    datasets_dir.mkdir(parents=True, exist_ok=True)
    extracted_dir = datasets_dir / "hotpotqa"
    if (extracted_dir / "corpus.jsonl").exists():
        logging.info("Reusing existing BEIR HotpotQA corpus at %s", extracted_dir)
        return extracted_dir

    try:
        from beir import util

        data_path = util.download_and_unzip(OFFICIAL_HOTPOTQA_URL, str(datasets_dir))
        return pathlib.Path(data_path)
    except ImportError:
        zip_path = datasets_dir / "hotpotqa.zip"
        if not zip_path.exists():
            logging.info("Downloading %s to %s", OFFICIAL_HOTPOTQA_URL, zip_path)
            urllib.request.urlretrieve(OFFICIAL_HOTPOTQA_URL, str(zip_path))
        logging.info("Extracting %s into %s", zip_path, datasets_dir)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(str(datasets_dir))
        return extracted_dir


def load_official_fullwiki_corpus(datasets_dir):
    """Download the official BEIR HotpotQA resources and return the fullwiki paragraph corpus."""
    try:
        from beir import util
        from beir.datasets.data_loader import GenericDataLoader
    except ImportError as error:
        raise ImportError(
            "The `beir` package is required to build the HotpotQA/TriviaQA fullwiki corpus. "
            "Install it before running this script."
        ) from error

    data_path = util.download_and_unzip(OFFICIAL_HOTPOTQA_URL, str(datasets_dir))
    corpus, _, _ = GenericDataLoader(data_path).load(split="test")
    return corpus


def write_jsonl(corpus, jsonl_file):
    """Write a Pyserini JsonCollection from a BEIR-style corpus dict."""
    jsonl_file.parent.mkdir(parents=True, exist_ok=True)

    with open(jsonl_file, "w", encoding="utf-8") as f:
        for doc_id, doc in corpus.items():
            title = (doc.get("title") or "").strip()
            text = (doc.get("text") or doc.get("contents") or "").strip()
            contents = f"{title} {text}".strip()
            f.write(
                json.dumps(
                    {"id": doc_id, "contents": contents},
                    ensure_ascii=False,
                )
                + "\n"
            )


def build_index(jsonl_dir, index_dir, threads=8):
    """Build the Pyserini Lucene index for the provided JsonCollection directory."""
    import importlib.util

    os.makedirs(index_dir, exist_ok=True)
    index_module = (
        "pyserini.index.lucene"
        if importlib.util.find_spec("pyserini.index.lucene") is not None
        else "pyserini.index"
    )

    cmd = [
        sys.executable,
        "-m",
        index_module,
        "--collection",
        "JsonCollection",
        "--generator",
        "DefaultLuceneDocumentGenerator",
        "--input",
        str(jsonl_dir),
        "--index",
        str(index_dir),
        "--threads",
        str(threads),
        "--storePositions",
        "--storeDocvectors",
        "--storeRaw",
    ]

    logging.info("Building index with Pyserini:\n%s", " ".join(cmd))
    subprocess.run(cmd, check=True)


def save_outputs(
    corpus,
    corpus_pkl,
    settings_pkl,
    index_dir,
    k1=0.9,
    b=0.4,
    source="official_fullwiki",
    corpus_sqlite=None,
):
    """Persist the retrieval corpus and BM25 settings for downstream inference."""
    corpus_pkl.parent.mkdir(parents=True, exist_ok=True)

    if corpus is not None:
        with open(corpus_pkl, "wb") as f:
            pickle.dump(corpus, f)

    settings_payload = {
        "index_dir": str(index_dir),
        "k1": k1,
        "b": b,
        "source": source,
    }
    if corpus_sqlite is not None:
        settings_payload["corpus_sqlite"] = str(corpus_sqlite)

    with open(settings_pkl, "wb") as f:
        pickle.dump(settings_payload, f)


def prepare_fullwiki_resources(
    *,
    work_dir,
    resource_tag,
    corpus_filename,
    settings_filename,
    initialize=True,
    threads=8,
    k1=0.9,
    b=0.4,
    source="official_fullwiki",
    low_ram=False,
):
    """
    Build independent full-wiki retrieval resources.

    We reuse the official BEIR HotpotQA Wikipedia corpus because it is an external,
    benchmark-independent full-wiki resource already used in this project for open retrieval.
    When `low_ram=True`, streams BEIR corpus.jsonl directly into SQLite + Pyserini JSONL
    instead of loading all ~5.2M documents into RAM (recommended for Google Colab).
    """
    work_dir = pathlib.Path(work_dir)
    datasets_dir = work_dir / "datasets"
    jsonl_dir = work_dir / "pyserini_corpus" / resource_tag
    jsonl_file = jsonl_dir / "corpus.jsonl"
    index_dir = work_dir / "pyserini_index" / resource_tag
    corpus_dir = work_dir / "corpus"
    corpus_pkl = corpus_dir / corpus_filename
    corpus_sqlite = corpus_dir / (pathlib.Path(corpus_filename).stem + ".sqlite")
    settings_pkl = corpus_dir / settings_filename

    logging.info(
        "Preparing independent full-wiki retrieval resources: tag=%s, corpus=%s, low_ram=%s",
        resource_tag,
        corpus_filename,
        low_ram,
    )

    if low_ram:
        data_dir = download_official_fullwiki_dir(datasets_dir)
        beir_jsonl = data_dir / "corpus.jsonl"
        num_docs = build_sqlite_and_pyserini_from_beir_jsonl(
            beir_corpus_jsonl=beir_jsonl,
            sqlite_path=corpus_sqlite,
            pyserini_jsonl_path=jsonl_file,
        )
        logging.info("Streamed %d documents into %s and %s", num_docs, corpus_sqlite, jsonl_file)
        corpus = None
    else:
        corpus = load_official_fullwiki_corpus(datasets_dir)
        write_jsonl(corpus, jsonl_file)

    if initialize:
        build_index(jsonl_dir, index_dir, threads=threads)
    else:
        logging.info("INITIALIZE=False, skipping index build.")

    save_outputs(
        corpus,
        corpus_pkl,
        settings_pkl,
        index_dir=index_dir,
        k1=k1,
        b=b,
        source=source,
        corpus_sqlite=corpus_sqlite if low_ram else None,
    )
    logging.info(
        "Retrieval resources ready: %s / %s",
        corpus_sqlite if low_ram else corpus_pkl,
        settings_pkl,
    )
