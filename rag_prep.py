"""Load, clean and chunk the Discord Activities guides + Tutorials (.mdx)."""
import re
from pathlib import Path

DOCS_BASE = "https://discord.com"
MAX_CHARS = 1500      # max chunk size (characters)
OVERLAP = 200         # overlap when a long section must be split

FRONTMATTER_RE = re.compile(r"^---\n(.*?)\n---\n", re.S)
FENCE = chr(96) * 3   # three backticks
CODE_FENCE_RE = re.compile(FENCE + r".*?" + FENCE, re.S)
IMG_MD_RE = re.compile(r"!\[([^\]]*)\]\(([^)\s]+)[^)]*\)")
LINK_MD_RE = re.compile(r"(?<!!)\[([^\]]+)\]\(([^)\s]+)\)")


def parse_frontmatter(text):
    meta = {}
    m = FRONTMATTER_RE.match(text)
    if m:
        for line in m.group(1).splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                meta[k.strip()] = v.strip().strip("'\"")
        text = text[m.end():]
    return meta, text


def _abs_url(href):
    if href.startswith("/"):
        return DOCS_BASE + href
    return href


def _clean_prose(t, images):
    """Clean everything that is NOT inside a code block."""
    # 1) MDX import / export lines (snippets, icons)
    t = re.sub(r"^\s*(import|export)\s.+$", "", t, flags=re.M)
    # 2) HTML / MDX comments
    t = re.sub(r"<!--.*?-->", "", t, flags=re.S)
    t = re.sub(r"\{/\*.*?\*/\}", "", t, flags=re.S)
    # 3) images -> keep alt text as a placeholder, remember the path (bonus 1)
    def _img(m):
        alt, src = m.group(1).strip(), m.group(2)
        images.append({"alt": alt, "src": src})
        return f"[Image: {alt}]" if alt else ""
    t = IMG_MD_RE.sub(_img, t)
    t = re.sub(r"<img[^>]*src=\"([^\"]+)\"[^>]*/?>",
               lambda m: (images.append({"alt": "", "src": m.group(1)}) or ""), t)
    # 4) Mintlify components that carry a title -> keep the title as text
    #    <Card title="Networking" href="/developers/..."> -> "Networking (https://...)"
    def _titled(m):
        attrs = m.group(2)
        title = re.search(r'title="([^"]+)"', attrs)
        href = re.search(r'href="([^"]+)"', attrs)
        out = ""
        if title:
            out = f"**{title.group(1)}**"
            if href:
                out += f" ({_abs_url(href.group(1))})"
            out += "\n"
        return out
    t = re.sub(r"<(Card|Step|Accordion|Tab|LinkButton)\b([^>]*?)/?>", _titled, t)
    # 5) every other JSX/HTML tag: drop the tag, keep the inner text
    t = re.sub(r"</?[A-Za-z][A-Za-z0-9]*(\s[^<>]*?)?/?>", "", t)
    # 6) relative links -> absolute URLs (an LLM / user can click them)
    t = LINK_MD_RE.sub(lambda m: f"[{m.group(1)}]({_abs_url(m.group(2))})", t)
    return t


def clean_mdx(body):
    """Return (clean_text, image_refs). Code blocks are kept verbatim."""
    images, parts, last = [], [], 0
    for m in CODE_FENCE_RE.finditer(body):
        parts.append(_clean_prose(body[last:m.start()], images))
        parts.append(m.group(0))
        last = m.end()
    parts.append(_clean_prose(body[last:], images))
    text = "".join(parts)
    text = re.sub(r"^\s*---\s*$", "", text, flags=re.M)      # horizontal rules
    text = "\n".join(l.rstrip() for l in text.splitlines())
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return text, images


def split_sections(text):
    """Split on ## / ### headings (outside code blocks). Returns [(h2, h3, body)]."""
    sections, h2, h3, buf, in_code = [], "", "", [], False
    for line in text.splitlines():
        if line.strip().startswith(FENCE):
            in_code = not in_code
        m = None if in_code else re.match(r"^(#{2,4})\s+(.*)", line)
        if m:
            if "\n".join(buf).strip():
                sections.append((h2, h3, "\n".join(buf).strip()))
            buf = []
            level, title = len(m.group(1)), m.group(2).strip()
            if level == 2:
                h2, h3 = title, ""
            else:
                h3 = title
            continue
        buf.append(line)
    if "\n".join(buf).strip():
        sections.append((h2, h3, "\n".join(buf).strip()))
    return sections


def split_long(body):
    """Split a long section on paragraph boundaries, never inside a code block."""
    if len(body) <= MAX_CHARS:
        return [body]
    # paragraphs, but glue code blocks to stay whole
    blocks, cur, in_code = [], [], False
    for line in body.splitlines():
        if line.strip().startswith(FENCE):
            in_code = not in_code
        cur.append(line)
        if not in_code and line.strip() == "":
            blocks.append("\n".join(cur).strip()); cur = []
    if cur:
        blocks.append("\n".join(cur).strip())
    blocks = [b for b in blocks if b]
    chunks, cur = [], ""
    for b in blocks:
        if cur and len(cur) + len(b) + 2 > MAX_CHARS:
            chunks.append(cur)
            tail = cur[-OVERLAP:]
            cut = tail.find("\n") if "\n" in tail else tail.find(" ")
            tail = tail[cut + 1:]                      # start the overlap on a clean line/word
            cur = (tail + "\n\n" + b) if FENCE not in tail else b
        else:
            cur = (cur + "\n\n" + b) if cur else b
    if cur:
        chunks.append(cur)
    return chunks


def load_docs(repo):
    repo = Path(repo)
    files = sorted((repo / "developers/activities").rglob("*.mdx")) + \
            sorted((repo / "developers/tutorials").glob("*.mdx"))
    chunks, all_images = [], []
    for f in files:
        rel = f.relative_to(repo).as_posix()
        meta, body = parse_frontmatter(f.read_text(encoding="utf-8"))
        title = meta.get("title", f.stem)
        url = DOCS_BASE + "/" + rel[:-4]
        clean, images = clean_mdx(body)
        for im in images:
            all_images.append({**im, "doc": rel, "title": title, "url": url})
        for h2, h3, sec in split_sections(clean):
            crumb = " > ".join(x for x in [title, h2, h3] if x)
            anchor = re.sub(r"[^a-z0-9]+", "-", (h3 or h2).lower()).strip("-")
            for i, piece in enumerate(split_long(sec)):
                if len(piece) < 40:          # tiny leftovers carry no information
                    continue
                chunks.append({
                    "id": f"{rel}::{len(chunks)}",
                    "text": f"{crumb}\n\n{piece}",   # breadcrumb prefix = context for embedding
                    "metadata": {"source": rel, "title": title, "section": crumb,
                                 "url": url + (f"#{anchor}" if anchor else ""),
                                 "category": "tutorial" if "/tutorials/" in rel else "activities"},
                })
    return files, chunks, all_images


if __name__ == "__main__":
    import sys, statistics
    files, chunks, imgs = load_docs(sys.argv[1])
    lens = [len(c["text"]) for c in chunks]
    print(len(files), "files", len(chunks), "chunks", "len min/median/max",
          min(lens), statistics.median(lens), max(lens), "images", len(imgs))
