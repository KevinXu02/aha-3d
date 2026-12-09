"""Select paths, keys, stable IDs and pages from complete local JSON evidence."""
def run(spec, out):
    from aha3d.json_query import query
    return query(**spec)
