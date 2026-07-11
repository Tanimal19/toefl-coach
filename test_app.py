"""Smoke test for the Textual UI: menu renders, history screen opens and closes,
writing screen walks through tasks. Run with `uv run python test_app.py`."""
import argparse
import asyncio

from textual.widgets import DataTable, Input, ListView, TextArea

from main import CoachApp, HistoryScreen, WritingScreen, _normalize


def make_args():
    return argparse.Namespace(llm_url="http://localhost:8080/v1", model="default", copy=False)


async def check():
    app = CoachApp(make_args())
    async with app.run_test() as pilot:
        menu = app.query_one(ListView)
        assert [item.id for item in menu.children] == [
            "full", "repeat", "interview", "writing", "history",
        ]
        assert app.query_one("#topic", Input).value == ""

        # open History and come back with Escape
        menu.index = 4
        await pilot.press("enter")
        assert isinstance(app.screen, HistoryScreen)
        table = app.screen.query_one(DataTable)
        assert [str(c.label) for c in table.columns.values()] == [
            "When", "Listen and Repeat", "Take an Interview", "Writing",
        ]
        await pilot.press("escape")
        assert not isinstance(app.screen, HistoryScreen)

        # writing screen: walk through one task of each kind
        tasks = [
            ("build", "We meet at noon."),
            ("email", {"scenario": "s", "to": "Ms. R", "points": ["a", "b", "c"]}),
            ("discussion", {"professor": "q?", "students": [{"name": "A", "post": "p"}]}),
        ]
        results = []
        app.push_screen(WritingScreen(tasks), results.append)
        await pilot.pause()
        assert isinstance(app.screen, WritingScreen)
        assert str(app.screen.query_one("#timer").content).startswith("⏱")
        for answer in ("We meet at noon.", "Dear Ms. R ...", "I agree with A."):
            app.screen.query_one(TextArea).text = answer
            await pilot.press("ctrl+s")
            await pilot.pause()
        assert results == [["We meet at noon.", "Dear Ms. R ...", "I agree with A."]]
        assert not isinstance(app.screen, WritingScreen)

    assert _normalize("  We meet, at Noon! ") == _normalize("we meet at noon.")
    assert _normalize("We meet at noon.") != _normalize("At noon we meet.")


if __name__ == "__main__":
    asyncio.run(check())
    print("ok")
