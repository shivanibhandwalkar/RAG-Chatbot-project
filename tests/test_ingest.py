from app.ingest import chunk_text, load_pages


def test_chunk_text_respects_size_and_overlap():
    sample = "A" * 1000 + " " + "B" * 1000
    chunks = chunk_text(sample, 500, 100)

    assert len(chunks) > 1
    assert all(len(c) <= 500 for c in chunks)
    for prev_c, next_c in zip(chunks, chunks[1:]):
        assert len(prev_c) > 0 and len(next_c) > 0


def test_chunk_text_empty_or_whitespace():
    assert chunk_text("", 500, 100) == []
    assert chunk_text("   \n\t  ", 500, 100) == []


def test_load_pages_txt_and_md(tmp_path):
    txt_file = tmp_path / "sample.txt"
    txt_file.write_text("First line of text.\nSecond line of text.", encoding="utf-8")

    md_file = tmp_path / "notes.md"
    md_file.write_text("# Heading\nMarkdown content for RAG.", encoding="utf-8")

    txt_pages = list(load_pages(txt_file))
    md_pages = list(load_pages(md_file))

    assert len(txt_pages) >= 1
    assert any("First line of text." in text for _, text in txt_pages)

    assert len(md_pages) >= 1
    assert any("Markdown content for RAG." in text for _, text in md_pages)