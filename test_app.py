"""Smoke test for the Textual UI: menu renders, history screen opens and closes.
Run with `uv run python test_app.py`."""
import argparse
import asyncio

from textual.widgets import DataTable, Input, ListView

from main import CoachApp, HistoryScreen


def make_args():
    return argparse.Namespace(llm_url="http://localhost:8080/v1", model="default", copy=False)


async def check():
    app = CoachApp(make_args())
    async with app.run_test() as pilot:
        menu = app.query_one(ListView)
        assert [item.id for item in menu.children] == ["full", "repeat", "interview", "history"]
        assert app.query_one("#topic", Input).value == ""

        # open History and come back with Escape
        menu.index = 3
        await pilot.press("enter")
        assert isinstance(app.screen, HistoryScreen)
        table = app.screen.query_one(DataTable)
        assert [str(c.label) for c in table.columns.values()] == [
            "When", "Listen and Repeat", "Take an Interview",
        ]
        await pilot.press("escape")
        assert not isinstance(app.screen, HistoryScreen)


if __name__ == "__main__":
    asyncio.run(check())
    print("ok")
