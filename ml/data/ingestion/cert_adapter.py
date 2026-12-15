"""Carnegie Mellon CERT Insider Threat Dataset adapter.

Official resource:
https://kilthub.cmu.edu/articles/dataset/Insider_Threat_Test_Dataset/12841247

This adapter maps CERT r4.2 / r5.2-style CSV logs into UnifiedEvent records.
It does NOT invent columns — it inspects available files and documents gaps.
Ground-truth answers (when present) are loaded separately for evaluation only.
"""

from __future__ import annotations

import logging
import tarfile
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import pandas as pd

from ml.data.ingestion.normalizer import EventNormalizer
from ml.data.ingestion.schema import EventSource, EventType, UnifiedEvent

logger = logging.getLogger(__name__)

# Expected CERT log filenames (version-dependent; presence is validated at runtime)
CERT_LOG_FILES = {
    "logon": "logon.csv",
    "device": "device.csv",
    "file": "file.csv",
    "email": "email.csv",
    "http": "http.csv",
}

LDAP_CANDIDATES = ("ldap.csv", "LDAP.csv", "employee_info.csv")


@dataclass
class DatasetSummary:
    dataset_path: str
    version_hint: str
    files_found: dict[str, str] = field(default_factory=dict)
    files_missing: list[str] = field(default_factory=list)
    row_counts: dict[str, int] = field(default_factory=dict)
    columns: dict[str, list[str]] = field(default_factory=dict)
    employee_count: Optional[int] = None
    date_range: Optional[dict[str, str]] = None
    ground_truth_available: bool = False
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset_path": self.dataset_path,
            "version_hint": self.version_hint,
            "files_found": self.files_found,
            "files_missing": self.files_missing,
            "row_counts": self.row_counts,
            "columns": self.columns,
            "employee_count": self.employee_count,
            "date_range": self.date_range,
            "ground_truth_available": self.ground_truth_available,
            "notes": self.notes,
        }


class CERTDatasetAdapter:
    """Load and map CERT Insider Threat dataset files into UnifiedEvent streams."""

    def __init__(
        self,
        dataset_path: str | Path,
        version: str = "r4.2",
        chunksize: Optional[int] = None,
    ) -> None:
        self.dataset_path = Path(dataset_path)
        self.version = version
        self.chunksize = chunksize
        self.normalizer = EventNormalizer(drop_duplicates=True)
        self._ldap: Optional[pd.DataFrame] = None
        self._answers: Optional[pd.DataFrame] = None

    # ------------------------------------------------------------------
    # Archive / discovery
    # ------------------------------------------------------------------

    def extract_archive(self, archive_path: str | Path, dest: Optional[Path] = None) -> Path:
        """Extract a .zip / .tar / .tar.gz CERT archive into dataset_path (or dest)."""
        archive_path = Path(archive_path)
        dest = dest or self.dataset_path
        dest.mkdir(parents=True, exist_ok=True)

        if zipfile.is_zipfile(archive_path):
            with zipfile.ZipFile(archive_path, "r") as zf:
                zf.extractall(dest)
            logger.info("Extracted ZIP archive %s -> %s", archive_path, dest)
            return dest

        if tarfile.is_tarfile(archive_path):
            with tarfile.open(archive_path, "r:*") as tf:
                tf.extractall(dest)
            logger.info("Extracted TAR archive %s -> %s", archive_path, dest)
            return dest

        raise ValueError(f"Unsupported archive format: {archive_path}")

    def locate_root(self) -> Path:
        """Find the directory that contains CERT CSV logs."""
        if not self.dataset_path.exists():
            raise FileNotFoundError(
                f"CERT dataset path not found: {self.dataset_path}. "
                "Download from https://kilthub.cmu.edu/articles/dataset/Insider_Threat_Test_Dataset/12841247 "
                "or use synthetic demonstration mode."
            )

        # Direct placement
        if (self.dataset_path / "logon.csv").exists():
            return self.dataset_path

        # Nested version folders (e.g., r4.2/logon.csv)
        candidates = list(self.dataset_path.rglob("logon.csv"))
        if candidates:
            return candidates[0].parent

        raise FileNotFoundError(
            f"Could not locate logon.csv under {self.dataset_path}. "
            "Ensure the CERT dataset is extracted correctly."
        )

    def inspect(self) -> DatasetSummary:
        """Inspect available CERT files and return a structured summary report."""
        notes: list[str] = []
        try:
            root = self.locate_root()
        except FileNotFoundError as exc:
            return DatasetSummary(
                dataset_path=str(self.dataset_path),
                version_hint=self.version,
                files_missing=list(CERT_LOG_FILES.values()),
                notes=[str(exc)],
            )

        files_found: dict[str, str] = {}
        files_missing: list[str] = []
        row_counts: dict[str, int] = {}
        columns: dict[str, list[str]] = {}

        for key, filename in CERT_LOG_FILES.items():
            path = root / filename
            if path.exists():
                files_found[key] = str(path)
                try:
                    df_head = pd.read_csv(path, nrows=5)
                    columns[key] = list(df_head.columns)
                    # Cheap row estimate via line count for large files
                    with path.open("rb") as fh:
                        row_counts[key] = max(sum(1 for _ in fh) - 1, 0)
                except Exception as exc:  # noqa: BLE001
                    notes.append(f"Failed reading {filename}: {exc}")
            else:
                files_missing.append(filename)

        # LDAP / org chart
        for name in LDAP_CANDIDATES:
            ldap_path = root / name
            if ldap_path.exists():
                files_found["ldap"] = str(ldap_path)
                ldap_df = pd.read_csv(ldap_path, nrows=1000)
                columns["ldap"] = list(ldap_df.columns)
                row_counts["ldap"] = len(pd.read_csv(ldap_path))
                break
        else:
            files_missing.append("ldap.csv (or employee_info.csv)")
            notes.append("Organizational LDAP file not found; department enrichment limited.")

        # Ground truth answers (various naming conventions across CERT releases)
        gt_available = False
        for pattern in ("answers*", "*answers*", "insiders.csv", "scenario*"):
            matches = list(root.glob(pattern)) + list(root.parent.glob(pattern))
            if matches:
                files_found["ground_truth"] = str(matches[0])
                gt_available = True
                notes.append(f"Ground-truth candidate found: {matches[0].name}")
                break
        if not gt_available:
            notes.append(
                "Ground-truth answer files not found in the expected locations. "
                "Evaluation against known scenarios will be unavailable until answers are provided."
            )

        employee_count = None
        date_range = None
        if "logon" in files_found:
            try:
                logon = pd.read_csv(files_found["logon"], usecols=lambda c: c.lower() in {"user", "date", "id"})
                user_col = next((c for c in logon.columns if c.lower() == "user"), None)
                date_col = next((c for c in logon.columns if c.lower() == "date"), None)
                if user_col:
                    employee_count = int(logon[user_col].nunique())
                if date_col:
                    dates = pd.to_datetime(logon[date_col], errors="coerce").dropna()
                    if len(dates):
                        date_range = {
                            "start": dates.min().isoformat(),
                            "end": dates.max().isoformat(),
                        }
            except Exception as exc:  # noqa: BLE001
                notes.append(f"Could not compute employee/date summary from logon.csv: {exc}")

        notes.append(
            "Unsupported or version-specific fields are preserved in UnifiedEvent.metadata "
            "when present; they are not fabricated."
        )

        return DatasetSummary(
            dataset_path=str(root),
            version_hint=self.version,
            files_found=files_found,
            files_missing=files_missing,
            row_counts=row_counts,
            columns=columns,
            employee_count=employee_count,
            date_range=date_range,
            ground_truth_available=gt_available,
            notes=notes,
        )

    # ------------------------------------------------------------------
    # LDAP enrichment
    # ------------------------------------------------------------------

    def load_ldap(self) -> pd.DataFrame:
        if self._ldap is not None:
            return self._ldap
        root = self.locate_root()
        for name in LDAP_CANDIDATES:
            path = root / name
            if path.exists():
                self._ldap = pd.read_csv(path)
                return self._ldap
        self._ldap = pd.DataFrame()
        return self._ldap

    def _department_for(self, user: str) -> Optional[str]:
        ldap = self.load_ldap()
        if ldap.empty:
            return None
        user_col = next((c for c in ldap.columns if c.lower() in {"user_id", "user", "employee_id"}), None)
        dept_col = next((c for c in ldap.columns if c.lower() in {"department", "dept", "role"}), None)
        if not user_col:
            return None
        matches = ldap[ldap[user_col].astype(str) == str(user)]
        if matches.empty:
            return None
        if dept_col:
            return str(matches.iloc[0][dept_col])
        return None

    # ------------------------------------------------------------------
    # Log loaders
    # ------------------------------------------------------------------

    def load_logon(self, limit: Optional[int] = None) -> list[UnifiedEvent]:
        root = self.locate_root()
        path = root / CERT_LOG_FILES["logon"]
        if not path.exists():
            logger.warning("logon.csv not found at %s", path)
            return []

        df = pd.read_csv(path, nrows=limit)
        # CERT columns typically: id, date, user, pc, activity
        events: list[UnifiedEvent] = []
        for row in df.itertuples(index=False):
            row_dict = row._asdict() if hasattr(row, "_asdict") else dict(zip(df.columns, row))
            # Normalize keys to lower for robust access
            lower = {str(k).lower(): v for k, v in row_dict.items()}
            activity = str(lower.get("activity", "Logon")).strip()
            if activity.lower() in {"logon", "login"}:
                etype = EventType.LOGIN
            elif activity.lower() in {"logoff", "logout"}:
                etype = EventType.LOGOUT
            else:
                etype = EventType.OTHER
            user = str(lower.get("user", "UNKNOWN"))
            try:
                event = UnifiedEvent(
                    event_id=str(lower.get("id", f"CERT-LOGON-{len(events)}")),
                    timestamp=lower.get("date"),
                    employee_id=user,
                    department=self._department_for(user),
                    event_type=etype,
                    resource=str(lower.get("pc", "")) or None,
                    action=activity.upper(),
                    device_id=str(lower.get("pc", "")) or None,
                    source=EventSource.CERT_LOGON,
                    metadata={k: v for k, v in row_dict.items()},
                    raw_source_file=str(path),
                    data_mode="cert",
                )
                events.append(event)
            except Exception as exc:  # noqa: BLE001
                logger.debug("Skipping invalid logon row: %s", exc)
        logger.info("Loaded %d logon events from CERT", len(events))
        return events

    def load_device(self, limit: Optional[int] = None) -> list[UnifiedEvent]:
        root = self.locate_root()
        path = root / CERT_LOG_FILES["device"]
        if not path.exists():
            return []
        df = pd.read_csv(path, nrows=limit)
        events: list[UnifiedEvent] = []
        for row in df.itertuples(index=False):
            row_dict = row._asdict() if hasattr(row, "_asdict") else dict(zip(df.columns, row))
            lower = {str(k).lower(): v for k, v in row_dict.items()}
            activity = str(lower.get("activity", "Connect")).strip()
            etype = EventType.USB_CONNECT if activity.lower() == "connect" else EventType.USB_DISCONNECT
            user = str(lower.get("user", "UNKNOWN"))
            try:
                events.append(
                    UnifiedEvent(
                        event_id=str(lower.get("id", f"CERT-DEV-{len(events)}")),
                        timestamp=lower.get("date"),
                        employee_id=user,
                        department=self._department_for(user),
                        event_type=etype,
                        resource=str(lower.get("pc", "")) or None,
                        action=activity.upper(),
                        device_id=str(lower.get("pc", "")) or None,
                        source=EventSource.CERT_DEVICE,
                        metadata={k: v for k, v in row_dict.items()},
                        raw_source_file=str(path),
                        data_mode="cert",
                    )
                )
            except Exception as exc:  # noqa: BLE001
                logger.debug("Skipping invalid device row: %s", exc)
        return events

    def load_file(self, limit: Optional[int] = None) -> list[UnifiedEvent]:
        root = self.locate_root()
        path = root / CERT_LOG_FILES["file"]
        if not path.exists():
            return []
        df = pd.read_csv(path, nrows=limit)
        events: list[UnifiedEvent] = []
        for row in df.itertuples(index=False):
            row_dict = row._asdict() if hasattr(row, "_asdict") else dict(zip(df.columns, row))
            lower = {str(k).lower(): v for k, v in row_dict.items()}
            activity = str(lower.get("activity", "File Open")).strip().lower()
            if "copy" in activity:
                etype = EventType.FILE_COPY
            elif "delete" in activity:
                etype = EventType.FILE_DELETE
            elif "write" in activity:
                etype = EventType.FILE_UPLOAD
            else:
                etype = EventType.FILE_ACCESS
            user = str(lower.get("user", "UNKNOWN"))
            filename = lower.get("filename") or lower.get("file") or lower.get("to_removable_media")
            try:
                events.append(
                    UnifiedEvent(
                        event_id=str(lower.get("id", f"CERT-FILE-{len(events)}")),
                        timestamp=lower.get("date"),
                        employee_id=user,
                        department=self._department_for(user),
                        event_type=etype,
                        resource=str(filename) if filename is not None else None,
                        action=activity.upper(),
                        device_id=str(lower.get("pc", "")) or None,
                        source=EventSource.CERT_FILE,
                        metadata={k: v for k, v in row_dict.items()},
                        raw_source_file=str(path),
                        data_mode="cert",
                    )
                )
            except Exception as exc:  # noqa: BLE001
                logger.debug("Skipping invalid file row: %s", exc)
        return events

    def load_email(self, limit: Optional[int] = None) -> list[UnifiedEvent]:
        root = self.locate_root()
        path = root / CERT_LOG_FILES["email"]
        if not path.exists():
            return []
        df = pd.read_csv(path, nrows=limit)
        events: list[UnifiedEvent] = []
        for row in df.itertuples(index=False):
            row_dict = row._asdict() if hasattr(row, "_asdict") else dict(zip(df.columns, row))
            lower = {str(k).lower(): v for k, v in row_dict.items()}
            user = str(lower.get("user", "UNKNOWN"))
            to_field = lower.get("to") or lower.get("recipient")
            try:
                events.append(
                    UnifiedEvent(
                        event_id=str(lower.get("id", f"CERT-EMAIL-{len(events)}")),
                        timestamp=lower.get("date"),
                        employee_id=user,
                        department=self._department_for(user),
                        event_type=EventType.EMAIL_SEND,
                        resource=str(to_field) if to_field is not None else None,
                        action="SEND",
                        device_id=str(lower.get("pc", "")) or None,
                        source=EventSource.CERT_EMAIL,
                        metadata={k: v for k, v in row_dict.items()},
                        raw_source_file=str(path),
                        data_mode="cert",
                    )
                )
            except Exception as exc:  # noqa: BLE001
                logger.debug("Skipping invalid email row: %s", exc)
        return events

    def load_http(self, limit: Optional[int] = None) -> list[UnifiedEvent]:
        root = self.locate_root()
        path = root / CERT_LOG_FILES["http"]
        if not path.exists():
            return []
        df = pd.read_csv(path, nrows=limit)
        events: list[UnifiedEvent] = []
        for row in df.itertuples(index=False):
            row_dict = row._asdict() if hasattr(row, "_asdict") else dict(zip(df.columns, row))
            lower = {str(k).lower(): v for k, v in row_dict.items()}
            user = str(lower.get("user", "UNKNOWN"))
            url = lower.get("url") or lower.get("content")
            try:
                events.append(
                    UnifiedEvent(
                        event_id=str(lower.get("id", f"CERT-HTTP-{len(events)}")),
                        timestamp=lower.get("date"),
                        employee_id=user,
                        department=self._department_for(user),
                        event_type=EventType.HTTP_ACCESS,
                        resource=str(url)[:500] if url is not None else None,
                        action="ACCESS",
                        device_id=str(lower.get("pc", "")) or None,
                        source=EventSource.CERT_HTTP,
                        metadata={k: v for k, v in row_dict.items()},
                        raw_source_file=str(path),
                        data_mode="cert",
                    )
                )
            except Exception as exc:  # noqa: BLE001
                logger.debug("Skipping invalid http row: %s", exc)
        return events

    def load_all(
        self,
        limit_per_source: Optional[int] = None,
        include_http: bool = False,
    ) -> list[UnifiedEvent]:
        """Load and merge CERT sources sorted by timestamp.

        HTTP logs are enormous; disabled by default for development unless needed.
        """
        events: list[UnifiedEvent] = []
        events.extend(self.load_logon(limit=limit_per_source))
        events.extend(self.load_device(limit=limit_per_source))
        events.extend(self.load_file(limit=limit_per_source))
        events.extend(self.load_email(limit=limit_per_source))
        if include_http:
            events.extend(self.load_http(limit=limit_per_source))
        events.sort(key=lambda e: e.timestamp)
        logger.info("Loaded %d total CERT events", len(events))
        return events

    def load_ground_truth(self) -> pd.DataFrame:
        """Load scenario answers when available. Used for evaluation only."""
        if self._answers is not None:
            return self._answers
        root = self.locate_root()
        for pattern in ("answers*", "*answers*", "insiders.csv"):
            matches = list(root.glob(pattern)) + list(root.parent.glob(pattern))
            for match in matches:
                if match.is_file() and match.suffix.lower() in {".csv", ".txt"}:
                    try:
                        self._answers = pd.read_csv(match)
                        logger.info("Loaded ground truth from %s", match)
                        return self._answers
                    except Exception as exc:  # noqa: BLE001
                        logger.warning("Failed to parse ground truth %s: %s", match, exc)
                elif match.is_dir():
                    # Some CERT packages ship answers as per-scenario folders
                    frames = []
                    for csv_file in match.rglob("*.csv"):
                        try:
                            frames.append(pd.read_csv(csv_file))
                        except Exception:  # noqa: BLE001
                            continue
                    if frames:
                        self._answers = pd.concat(frames, ignore_index=True)
                        return self._answers
        self._answers = pd.DataFrame()
        return self._answers
