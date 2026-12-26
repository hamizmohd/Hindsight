"""Change saved data behind the back of Hindsight, on either database."""


def edit(store, *statements):
    """Returns how many rows the last statement changed."""
    with store.write() as db:
        for sql, *args in ((s,) if isinstance(s, str) else s for s in statements):
            changed = db.execute(sql, args).rowcount
    return changed


def edit_events(store, sql):
    """Whoever owns the database can remove the triggers that protect the events."""
    names = ("events_no_update", "events_no_delete")
    if type(store.engine).__name__ == "Postgres":
        names = ("events_no_change ON events",)
    edit(store, *(f"DROP TRIGGER {name}" for name in names), sql)
