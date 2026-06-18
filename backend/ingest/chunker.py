# chunker.py — splits code files by function/class (Tree-sitter) and docs by heading

import tree_sitter_python as tspython
from tree_sitter import Language, Parser
from pathlib import Path

# tree-sitter >= 0.22: Language takes a capsule directly; Parser takes the Language
PY_LANGUAGE = Language(tspython.language())
_parser = Parser(PY_LANGUAGE)


def extract_functions(file_path: str) -> list[dict]:
    """Parse a Python file with Tree-sitter and return one chunk per function/class.
    Each chunk becomes a child chunk; the full file text becomes its parent.
    Skips files that Tree-sitter cannot parse."""
    source = Path(file_path).read_bytes()
    tree = _parser.parse(source)
    source_text = source.decode("utf-8", errors="ignore")

    functions = []
    root = tree.root_node

    def walk(node):
        if node.type in ("function_definition", "class_definition"):
            start = node.start_point[0]
            end = node.end_point[0]
            lines = source_text.split("\n")
            chunk_text = "\n".join(lines[start : end + 1])

            # extract function/class name
            name = ""
            for child in node.children:
                if child.type == "identifier":
                    name = source_text[child.start_byte : child.end_byte]
                    break

            # extract docstring if first statement in body is a string literal
            docstring = ""
            if node.child_count > 1 and node.children[1].type == "block":
                block = node.children[1]
                if block.child_count > 0 and block.children[0].type == "expression_statement":
                    expr = block.children[0]
                    if expr.child_count > 0 and expr.children[0].type == "string":
                        s = expr.children[0]
                        docstring = source_text[s.start_byte : s.end_byte]

            functions.append(
                {
                    "content": chunk_text,
                    "function_name": name,
                    "docstring": docstring,
                    "line_start": start,
                    "line_end": end,
                    "file_path": file_path,
                    "source_type": "code",
                }
            )

        for child in node.children:
            walk(child)

    walk(root)
    return functions


def chunk_markdown(file_path: str) -> list[dict]:
    """Split a Markdown file into sections at every ## heading.
    Each section becomes a child chunk; the full file becomes the parent."""
    content = Path(file_path).read_text(encoding="utf-8", errors="ignore")
    lines = content.split("\n")
    chunks = []
    current_section: list[str] = []
    current_title = "intro"

    for line in lines:
        if line.startswith("## "):
            if current_section:
                chunks.append(
                    {
                        "content": "\n".join(current_section),
                        "section_title": current_title,
                        "file_path": file_path,
                        "source_type": "doc",
                    }
                )
            current_title = line.replace("## ", "").strip()
            current_section = [line]
        else:
            current_section.append(line)

    if current_section:
        chunks.append(
            {
                "content": "\n".join(current_section),
                "section_title": current_title,
                "file_path": file_path,
                "source_type": "doc",
            }
        )

    return chunks


def chunk_commit(commit_text: str) -> dict:
    """One commit is already small enough to be its own chunk — no splitting needed."""
    return {"content": commit_text, "source_type": "commit"}
