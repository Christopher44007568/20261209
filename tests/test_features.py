import unittest

from cmstream import parse_document


def children(document):
    return document.children


class FenceTests(unittest.TestCase):
    def test_fence_keeps_inline_syntax_literal(self):
        document = parse_document("```\n*a* [x](y) `z`\n```\n")
        block = children(document)[0]
        self.assertEqual(block.type, "code_block")
        self.assertEqual(block.attrs["value"], "*a* [x](y) `z`\n")
        self.assertEqual(block.children, [])

    def test_fence_length_and_marker_must_match(self):
        document = parse_document("````\n```\nstill code\n````\n")
        self.assertEqual(children(document)[0].attrs["value"], "```\nstill code\n")

    def test_tilde_fence(self):
        document = parse_document("~~~ json\n{\"x\": 1}\n~~~\n")
        self.assertEqual(children(document)[0].attrs["info"], "json")


class InlineTests(unittest.TestCase):
    def test_nested_emphasis(self):
        document = parse_document("**a *b* c** and *a **b** c*\n")
        paragraph = children(document)[0]
        self.assertEqual(paragraph.children[0].type, "strong")
        self.assertIn("em", [node.type for node in paragraph.children])

    def test_code_span_and_link(self):
        document = parse_document("a `x` [y](/z \"t\")\n")
        node_types = [node.type for node in children(document)[0].children]
        self.assertIn("code_inline", node_types)
        self.assertIn("link", node_types)
        link = next(
            node for node in children(document)[0].children if node.type == "link"
        )
        self.assertEqual(link.attrs["destination"], "/z")
        self.assertEqual(link.attrs["title"], "t")

    def test_reference_forms(self):
        document = parse_document(
            "[full][id] [id][] [id]\n\n[id]: /url \"title\"\n"
        )
        paragraph = children(document)[0]
        links = [node for node in paragraph.children if node.type == "link"]
        self.assertEqual(len(links), 3)
        self.assertEqual(links[0].attrs["destination"], "/url")
        self.assertEqual(links[1].attrs["destination"], "/url")
        self.assertEqual(links[2].attrs["destination"], "/url")

    def test_forward_reference_resolves_at_eof(self):
        document = parse_document("[a][later]\n\n[later]: /target\n")
        node = children(document)[0].children[0]
        self.assertEqual(node.type, "link")
        self.assertEqual(node.attrs["destination"], "/target")

    def test_undefined_reference_stays_literal(self):
        document = parse_document("[a][missing]\n")
        text = children(document)[0].children[0]
        self.assertEqual(text.type, "text")
        self.assertEqual(text.attrs["value"], "[a][missing]")

    def test_duplicate_reference_uses_first(self):
        document = parse_document("[x][r]\n\n[r]: /one\n[r]: /two\n")
        link = children(document)[0].children[0]
        self.assertEqual(link.attrs["destination"], "/one")
        self.assertEqual(document.references["r"]["destination"], "/one")

    def test_unicode_and_entities(self):
        document = parse_document("中文 &amp; *强调*\n")
        values = [
            node.attrs.get("value")
            for node in children(document)[0].children
            if node.type == "text"
        ]
        self.assertEqual("".join(value for value in values if value), "中文 & ")


class ListTests(unittest.TestCase):
    def test_nested_list_levels(self):
        document = parse_document("- a\n  - b\n    - c\n- d\n")
        root_list = children(document)[0]
        self.assertEqual(root_list.type, "list")
        self.assertEqual(len(root_list.children), 2)
        first = root_list.children[0]
        nested = first.children[1]
        self.assertEqual(nested.type, "list")
        deepest = nested.children[0].children[1]
        self.assertEqual(deepest.type, "list")

    def test_ordered_list(self):
        document = parse_document("3. a\n4. b\n")
        listing = children(document)[0]
        self.assertTrue(listing.attrs["ordered"])
        self.assertEqual(listing.attrs["start"], 3)
        self.assertEqual(len(listing.children), 2)

    def test_blank_line_does_not_split_sibling_list(self):
        document = parse_document("- a\n\n- b\n")
        listing = children(document)[0]
        self.assertEqual(listing.type, "list")
        self.assertEqual(len(listing.children), 2)

    def test_fence_inside_list(self):
        document = parse_document("- a\n  ```\n  code\n  ```\n")
        item = children(document)[0].children[0]
        self.assertEqual(item.children[1].type, "code_block")
        self.assertEqual(item.children[1].attrs["value"], "code\n")


class CanonicalizationTests(unittest.TestCase):
    def test_empty_document(self):
        document = parse_document("")
        self.assertEqual(document.to_dict()["children"], [])
        self.assertEqual(document.digest(), parse_document("", chunk_size=1).digest())

    def test_adjacent_text_nodes_are_merged(self):
        document = parse_document("foo_bar_baz\n")
        paragraph = document.to_dict()["children"][0]
        self.assertEqual(len(paragraph["children"]), 1)
        self.assertEqual(paragraph["children"][0]["attrs"]["value"], "foo_bar_baz")


if __name__ == "__main__":
    unittest.main()
