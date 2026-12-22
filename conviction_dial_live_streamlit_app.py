# ... existing code ...
# Ensure local src/ package or flat top-level files are importable on Streamlit Cloud
ROOT = Path(__file__).resolve().parent
SRC_DIR = ROOT / "src"
if SRC_DIR.exists() and str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    from conviction_dial.backtest import backtest  # noqa: E402
    from conviction_dial.data import download_dataset, load_dataset  # noqa: E402
except ModuleNotFoundError:
    from backtest import backtest  # noqa: E402
    from data import download_dataset, load_dataset  # noqa: E402
# ... existing code ...
@st.cache_data(show_spinner=False, ttl=1800)
def load_cached_prices(config: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load the validated local adjusted-close dataset snapshot (folder or flat layout)."""
    try:
        return load_dataset(config, ROOT)
    except Exception:
        flat_csv = ROOT / "adjusted_close.csv"
        flat_manifest = ROOT / "manifest.json"
        if flat_csv.exists():
            df = pd.read_csv(flat_csv, index_col=0, parse_dates=True)
            manifest = json.loads(flat_manifest.read_text(encoding="utf-8")) if flat_manifest.exists() else {}
            return df, manifest
        raise


def load_social_snapshot() -> dict[str, Any]:
    """Load saved point-in-time social sentiment snapshot if present."""
    for snap_path in (
        ROOT / "data" / "processed" / "social_sentiment_snapshot.json",
        ROOT / "social_sentiment_snapshot.json",
    ):
        if snap_path.exists():
            try:
                return json.loads(snap_path.read_text(encoding="utf-8"))
            except Exception:
                return {}
    return {}
# ... existing code ...
    else:
        for local_sig in (ROOT / "results" / "monthly_signals.csv", ROOT / "monthly_signals.csv"):
            if local_sig.exists():
                st.dataframe(pd.read_csv(local_sig).tail(24), use_container_width=True, hide_index=True)
                break
        else:
            st.warning("No monthly_signals.csv found.")