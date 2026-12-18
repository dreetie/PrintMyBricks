"""Credits for the LDraw library files a conversion used.

The LDraw parts library is licensed under CC BY 4.0 (some older files CC BY 2.0), and
LDraw.org treats a mesh or CAD model converted from it as an adaptation. Sharing one
means crediting the authors of every file it was made from, naming the licence and
saying that it was changed. `credits_text` writes that as plain text, one block per file.
"""
import os
import re

TOOL_URL = "https://github.com/dreetie/PrintMyBricks"
LIBRARY_URL = "https://library.ldraw.org"


def file_info(path):
    """Header fields of one LDraw file: title, name, authors, licence, editors."""
    info = {"title": "", "name": os.path.basename(path), "author": "", "license": "", "editors": []}
    with open(path, encoding="utf-8", errors="replace") as f:
        for n, line in enumerate(f):
            tok = line.strip()
            if not tok.startswith("0"):
                if tok:
                    break          # geometry starts: the header is over
                continue
            body = tok[1:].strip()
            if n == 0 and not body.startswith("Name:"):
                info["title"] = body
            elif body.startswith("Name:"):
                info["name"] = body[5:].strip()
            elif body.startswith("Author:"):
                info["author"] = body[7:].strip()
            elif body.startswith("!LICENSE"):
                info["license"] = body[8:].strip()
            elif body.startswith("!HISTORY"):
                m = re.search(r"[\[{]([^\]}]+)[\]}]", body)
                if m and m.group(1).strip().lower() not in ("ptadmin", "unknown") and m.group(1).strip() not in info["editors"]:
                    info["editors"].append(m.group(1).strip())
    return info


def _licence_name(text):
    m = re.search(r"CC BY(?:-SA)? \d\.\d", text or "")
    if m:
        return m.group(0)
    # older LDraw files: "Redistributable under CCAL version 2.0" = CC BY 2.0
    m = re.search(r"CCAL version (\d\.\d)", text or "")
    return f"CC BY {m.group(1)}" if m else (text or "no licence line")


def model_header(lines):
    """Title, author and licence from the header of a model file (its first lines)."""
    info = {"title": "", "name": "", "author": "", "license": ""}
    for n, line in enumerate(lines[:40]):
        tok = line.strip()
        if not tok.startswith("0"):
            if tok:
                break
            continue
        body = tok[1:].strip()
        if n == 0 and not re.match(r"(Name|Author|FILE)\b", body, re.I):
            info["title"] = body
        elif body.startswith("Name:"):
            info["name"] = body[5:].strip()
        elif body.startswith("Author:"):
            info["author"] = body[7:].strip()
        elif body.startswith("!LICENSE"):
            info["license"] = body[8:].strip()
    return info


def _has_credit(model):
    # our own Mecabricks conversions say "Author: converted from Mecabricks by PrintMyBricks"
    return bool(model and (model.get("license") or (model.get("author")
                                                    and "PrintMyBricks" not in model["author"])))


def model_credit_lines(model):
    """Credits for the model itself (who built it in LDraw, its licence, where it came
    from), e.g. a set from the LDraw Official Model Repository. [] when the file says
    nothing about its author or licence (e.g. your own model)."""
    if not _has_credit(model):
        return []
    lines = [f"Model: {model.get('title') or model.get('name') or 'model'}"]
    if model.get("set"):
        lines.append(f"  Set: {model['set']}")
    lines.append(f"  Author: {model.get('author') or 'unknown'}")
    if model.get("license"):
        lines.append(f"  Licence: {_licence_name(model['license'])} ({model['license']})")
    if model.get("source"):
        lines.append(f"  Source: {model['source']}")
    lines.append("  Changes: the model was split into its parts, converted to printable meshes and laid")
    lines.append("  out per colour on build plates.")
    return lines


def model_attribution(model):
    """One line for file metadata: the model, its author and licence."""
    if not _has_credit(model):
        return ""
    return (f"Model {model.get('title') or model.get('name') or ''} by {model.get('author') or 'unknown'}"
            + (f", {_licence_name(model['license'])}" if model.get("license") else "")
            + (f", from {model['source']}" if model.get("source") else "")).replace("  ", " ")


def credits_text(part, paths, outputs=(), model=None):
    """Plain-text credits for the files in `paths` (the files a conversion read).

    part: the converted part's file name; outputs: names of the files made from it;
    model: header of the whole model it came from (model_header, plus set/source), if any."""
    paths = set(paths)
    # Files that are gone by now (e.g. temporary parts embedded in a model, such as the
    # Mecabricks meshes mb-*.dat) aren't from the library: list their names, don't read them.
    gone = sorted(os.path.basename(p) for p in paths if not os.path.isfile(p))
    infos = sorted((file_info(p) for p in paths if os.path.isfile(p)), key=lambda i: i["name"].lower().replace("\\", "/"))
    licences = sorted({_licence_name(i["license"]) for i in infos})
    lines = [
        f"Credits for {part}",
        "",
        f"Made with PrintMyBricks ({TOOL_URL}) from the LDraw.org Parts Library ({LIBRARY_URL}).",
        f"Licence of the source files: {', '.join(licences)}, as stated in each file below",
        "(see CAreadme.txt in the library). A mesh or CAD model made from them is an adaptation:",
        "keep these credits with it when you share it.",
        "",
        "Made from them: " + (", ".join(outputs) if outputs else "CAD and mesh files") + ".",
        "Changes: for STEP, the circles were rebuilt as true arcs, cylinders and cones and the",
        "pieces joined into one solid; for the meshes, gaps were closed, and the smooth mesh",
        "was subdivided.",
        "LDraw is a trademark of the Estate of James Jessiman. LEGO is a trademark of the LEGO Group,",
        "which does not sponsor, authorize or endorse this.",
    ]
    mlines = model_credit_lines(model)
    if mlines:
        lines += ["", "The model (keep this credit too when you share what you made from it):"] + mlines
    lines += [
        "",
        f"Source files ({len(infos)}):",
    ]
    for i in infos:
        name = i["name"].replace("\\", "/")
        lines.append("")
        lines.append(f"{name}" + (f"  {i['title']}" if i["title"] else ""))
        lines.append(f"  Author: {i['author'] or 'unknown'}")
        if i["editors"]:
            lines.append(f"  Edited by: {', '.join(i['editors'])}")
        lines.append(f"  Licence: {i['license'] or 'no licence line'}")
    if gone:
        lines += ["", "Not from the LDraw library (embedded in the model, e.g. Mecabricks meshes), no credits above:",
                  "  " + ", ".join(gone)]
    return "\n".join(lines) + "\n"


# Short attribution written into every exported file whose format has room for it
# (the full list of authors is in the .credits.txt file that comes with each conversion).
ATTRIBUTION = ("Made from the LDraw parts library (ldraw.org), CC BY 4.0; adapted by PrintMyBricks. "
               "Authors: see the .credits.txt file that comes with it")
ATTRIBUTION_SHORT = "LDraw library (ldraw.org) CC BY 4.0"


def write_credits(part, paths, path, outputs=(), model=None):
    with open(path, "w", encoding="utf-8") as f:
        f.write(credits_text(part, paths, outputs, model))
    return path
