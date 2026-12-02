import re
import sys


def main():
    path = sys.argv[1]
    text = open(path, "r", encoding="utf-8", errors="replace").read()
    text = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", text)

    stores = re.findall(r"prefix STORE (\d+) \((\d+) tokens, (\w+)\)", text)
    reuses = re.findall(r"prefix REUSE (\d+) \((\d+) tokens, (\w+)\)", text)
    scales = re.findall(r"DetailScale: preset scale = ([\d.]+)", text)
    cached = re.findall(r"cached prefix (\d+)", text)
    failed = "generate failed" in text or "images saved" not in text
    disabled = "insufficient memory for prefix caching" in text

    print(f"file: {path}")
    print(f"stores: {stores}")
    print(f"reuses: {len(reuses)} unique ids={sorted(set(r[0] for r in reuses))}")
    print(f"detail scales: {scales}")
    print(f"cached prefix ids: {cached}")
    print(f"prefix disabled: {disabled}")
    print(f"failed: {failed}")
    ok = (
        not failed
        and len({s[0] for s in stores}) == 2
        and len(reuses) > 0
        and not disabled
    )
    print("RESULT:", "OK" if ok else "CHECK")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
