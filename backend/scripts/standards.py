"""Standards table tools. Run from backend/.

    python scripts/standards.py build                     parse every standards PDF in the course folder → Parquet,
                                                          and pre-compute embeddings (do this before the demo)
    python scripts/standards.py lookup SS.8.E.2.2         exact code lookup
    python scripts/standards.py search "tariffs and government spending"   top-5 semantic matches
    python scripts/standards.py summary                   rows per grade / strand
"""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import course  # noqa: E402
from app.config import settings  # noqa: E402


def main() -> None:
    cmd, *args = sys.argv[1:] or ["summary"]
    rows = course.standards(filtered=False)
    src = {r.get("source", "examples") for r in rows}
    print(f"{len(rows)} standards from {', '.join(sorted(src))}  (course dir: {settings.course_dir})")

    if cmd == "build":
        from app.nodes.rubric_or_rag_eval import _standards_index

        _standards_index(tuple(r.get("embed_text") or f'{r["id"]}: {r["text"]}' for r in course.standards()))
        print("embeddings cached in", settings.data_dir / "standards")
    elif cmd == "lookup":
        for code in args:
            r = course.standard(code)
            if not r:
                print(code, "not found")
                continue
            for k, v in r.items():
                if v and k != "embed_text":
                    print(f"  {k:15} {v}")
    elif cmd == "search":
        from app.nodes.rubric_or_rag_eval import describe_standard, embed, retrieve_standards

        q = embed([" ".join(args)])[0]
        for r, sim in retrieve_standards(q, course.standards(), k=5):
            print(f"  {sim:.3f}  {describe_standard(r)[:220]}")
    elif cmd == "summary":
        print("by grade: ", dict(Counter(r.get("grade", "?") for r in rows)))
        print("by strand:", dict(Counter(r.get("strand", "?") for r in rows)))
    else:
        print(__doc__)


if __name__ == "__main__":
    main()
