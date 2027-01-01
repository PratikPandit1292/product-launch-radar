"""The short name of a product, used in folder names and as `products.slug`."""

import re


def slugify(text: str) -> str:
    """Turn a product name into a folder name: "iPhone 17 Pro" becomes "iphone-17-pro"."""
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return slug or "product"
