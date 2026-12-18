"""Physlint -> per-episode flags for the rules-only baseline.

Physlint (the author's data linter, https://github.com/pranayjoshi/physlint, installed from the local checkout)
validates a LeRobot dataset and reports findings. Each finding has a rule id, a severity and a location; the
location names an episode for per-episode rules and leaves it empty for dataset-wide ones. This module runs it
and maps findings to cache ids through each cache file's meta["episode_index"].

    python -m surprisecurate.physlint_flags --repo-id RoboColosseum/so101-stack-cubes \
        --revision 14dfe1059c1c3be29244612d0f1eb0a03aa78a98 --cache cache/ \
        --out results_flags/so101_stack_cubes_physlint.json --details results_flags/so101_stack_cubes_physlint_details.json

Output (--out): {"ep_00012": true, "ep_00013": false, ...}, one entry per cache file. That is the format
`surprisecurate.rules.merge_external` and `experiment.py --external-flags` read.

What counts as a flag
---------------------
An episode is flagged when at least one finding
  * is located in that episode (location.episode set),
  * has severity >= --min-severity (default "error"; order: notice < warning < error < critical), and
  * comes from a content rule, not a metadata rule. Rule ids starting with "manifest." or "episode." check
    info.json / episode tables / file layout, not the recorded signals; they are excluded unless
    --include-metadata is given.
Dataset-wide findings (no episode) never become per-episode flags; they are kept in the details file.

Physlint only reports on the dataset it is given. Corruption planted into cached latents (corrupt.py) is not in
the Hugging Face files, so Physlint cannot see it; it describes the source dataset's own defects.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

SEVERITIES = ("notice", "warning", "error", "critical")  # ascending
METADATA_PREFIXES = ("manifest.", "episode.")


def severity_rank(name: str) -> int:
    try:
        return SEVERITIES.index(str(name).lower())
    except ValueError:
        raise ValueError(f"unknown severity {name!r}; choose from {SEVERITIES}") from None


def _as_dict(report: Any) -> dict:
    """Accept a physlint Report (pydantic) or its dict / JSON form."""
    if isinstance(report, dict):
        return report
    if hasattr(report, "model_dump"):
        return report.model_dump(mode="json")
    raise TypeError(f"cannot read a Physlint report from {type(report).__name__}")


def episode_number(identifier: str, id_to_index: dict[str, int] | None = None) -> int | None:
    """LeRobot episode index of a Physlint episode identifier: the inventory's mapping if given, else the
    trailing digits of the identifier ("episode_000012" -> 12)."""
    if id_to_index and identifier in id_to_index:
        return int(id_to_index[identifier])
    m = re.search(r"(\d+)$", str(identifier))
    return int(m.group(1)) if m else None


def cache_index_map(cache: Path) -> dict[int, str]:
    """{LeRobot episode_index: cache id} from each ep_*.pt's meta["episode_index"] (not from the file name)."""
    import torch

    out: dict[int, str] = {}
    for f in sorted(Path(cache).glob("ep_*.pt")):
        meta = torch.load(f, map_location="cpu", weights_only=True).get("meta", {})
        if "episode_index" not in meta:
            raise KeyError(f"{f} has no meta['episode_index']")
        idx = int(meta["episode_index"])
        if idx in out:
            raise ValueError(f"episode_index {idx} appears in both {out[idx]} and {f.stem}")
        out[idx] = f.stem
    if not out:
        raise FileNotFoundError(f"no ep_*.pt files in {cache}")
    return out


def map_report(report: Any, index_to_cache: dict[int, str], id_to_index: dict[str, int] | None = None,
               min_severity: str = "error", include_metadata: bool = False) -> tuple[dict[str, bool], dict]:
    """Findings -> ({cache id: flagged}, details). Pure function: no I/O, no Physlint import."""
    rep = _as_dict(report)
    floor = severity_rank(min_severity)
    flags = {cid: False for cid in index_to_cache.values()}
    per_ep: dict[str, dict[str, dict]] = {}
    dataset_level: list[dict] = []
    ignored = {"below_min_severity": 0, "metadata_rule": 0, "episode_not_in_cache": 0, "unmapped_episode": 0}
    ignored_ids: dict[str, set] = {"episode_not_in_cache": set(), "unmapped_episode": set()}
    for res in rep.get("results", []):
        for f in res.get("findings", []):
            rule, sev = f["rule_id"], str(f["severity"]).lower()
            ep = (f.get("location") or {}).get("episode")
            if ep is None:
                dataset_level.append({"rule_id": rule, "severity": sev, "message": f.get("message", "")})
                continue
            if severity_rank(sev) < floor:
                ignored["below_min_severity"] += 1
                continue
            if rule.startswith(METADATA_PREFIXES) and not include_metadata:
                ignored["metadata_rule"] += 1
                continue
            idx = episode_number(ep, id_to_index)
            if idx is None:
                ignored["unmapped_episode"] += 1
                ignored_ids["unmapped_episode"].add(str(ep))
                continue
            cid = index_to_cache.get(idx)
            if cid is None:
                ignored["episode_not_in_cache"] += 1
                ignored_ids["episode_not_in_cache"].add(str(ep))
                continue
            flags[cid] = True
            slot = per_ep.setdefault(cid, {"episode_index": idx, "episode_identifier": str(ep), "rules": {}})
            r = slot["rules"].setdefault(rule, {"severity": sev, "count": 0, "first_message": f.get("message", "")})
            r["count"] += 1
            if severity_rank(sev) > severity_rank(r["severity"]):
                r["severity"] = sev
    details = {
        "physlint_version": rep.get("physlint_version"),
        "report_status": rep.get("status"),
        "source": rep.get("dataset_path"),
        "source_revision": rep.get("source_revision"),
        "min_severity": min_severity,
        "include_metadata_rules": include_metadata,
        "n_cache_episodes": len(flags),
        "n_flagged": sum(flags.values()),
        "rule_summary": {r["rule_id"]: {"status": r["status"], "findings": len(r.get("findings", [])),
                                        **({"reason": r["reason"]} if r.get("reason") else {})}
                         for r in rep.get("results", [])},
        "dataset_level_findings": dataset_level,
        "ignored_findings": ignored,
        "ignored_episode_identifiers": {k: sorted(v) for k, v in ignored_ids.items() if v},
        "episodes": {cid: per_ep[cid] for cid in sorted(per_ep)},
    }
    return flags, details


def run_physlint(repo_id: str | None, revision: str | None, local_path: Path | None, hub_cache: Path | None,
                 offline: bool, config: Path | None):
    """(report, {identifier: episode_index}) from Physlint's public Python API (check_dataset, inspect_dataset)."""
    from physlint import check_dataset, inspect_dataset

    if local_path is not None:
        source: str | Path = local_path
    else:
        if not repo_id or not revision:
            raise ValueError("give --repo-id and --revision (a full commit), or --local-path")
        source = f"hf://datasets/{repo_id}@{revision}"
    kw: dict[str, Any] = {"offline": offline}
    if hub_cache is not None:
        kw["cache_dir"] = hub_cache
    inv = inspect_dataset(source, **kw)
    id_to_index = {e.identifier: int(e.index) for e in inv.episodes}
    report = check_dataset(source, config_path=config, **kw)
    return report, id_to_index


def default_hub_cache() -> Path | None:
    try:
        from lerobot.utils.constants import HF_LEROBOT_HUB_CACHE

        return Path(HF_LEROBOT_HUB_CACHE)
    except Exception:  # noqa: BLE001 - lerobot is optional here
        return None


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--repo-id", default=None, help="Hugging Face dataset id")
    p.add_argument("--revision", default=None, help="full commit sha (Physlint requires a pinned revision)")
    p.add_argument("--local-path", type=Path, default=None, help="a local LeRobot directory instead of --repo-id")
    p.add_argument("--cache", type=Path, required=True, help="latent cache dir (ep_*.pt with meta.episode_index)")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--details", type=Path, default=None)
    p.add_argument("--min-severity", default="error", choices=SEVERITIES)
    p.add_argument("--include-metadata", action="store_true",
                   help='also flag episodes for "manifest." and "episode." rules (metadata checks)')
    p.add_argument("--hub-cache", type=Path, default=None,
                   help="Hugging Face cache dir for the dataset (default: LeRobot's hub cache, so no second copy)")
    p.add_argument("--offline", action="store_true", help="use only files already in the hub cache")
    p.add_argument("--config", type=Path, default=None, help="a physlint.yaml (trusted; its plugins stay disabled)")
    p.add_argument("--report-json", type=Path, default=None, help="also write Physlint's full report here")
    a = p.parse_args()

    index_to_cache = cache_index_map(a.cache)
    hub_cache = a.hub_cache or (default_hub_cache() if a.local_path is None else None)
    report, id_to_index = run_physlint(a.repo_id, a.revision, a.local_path, hub_cache, a.offline, a.config)
    if a.report_json:
        a.report_json.parent.mkdir(parents=True, exist_ok=True)
        a.report_json.write_text(report.model_dump_json(indent=1))
    flags, details = map_report(report, index_to_cache, id_to_index, a.min_severity, a.include_metadata)
    details.update({"repo_id": a.repo_id, "revision": a.revision, "cache": str(a.cache)})
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(flags, indent=1))
    if a.details:
        a.details.parent.mkdir(parents=True, exist_ok=True)
        a.details.write_text(json.dumps(details, indent=1))
    d = details
    print(f"physlint {d['physlint_version']}: report {d['report_status']}, "
          f"{sum(r['findings'] for r in d['rule_summary'].values())} findings, "
          f"{len(d['dataset_level_findings'])} dataset-level; flagged {d['n_flagged']}/{d['n_cache_episodes']} cache "
          f"episodes (min severity {a.min_severity}) -> {a.out}")


if __name__ == "__main__":
    main()
