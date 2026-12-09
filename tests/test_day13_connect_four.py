import copy
import dataclasses
import random
import re

import pytest

import genai30.connect4.__main__ as cli
from genai30.connect4 import (COLS, ROWS, WINDOWS, Board, Fixture, Game, IllegalMove, Standing, describe, evaluate,
                              format_standings, llm_player, minimax_player, parse_move, play_game,
                              play_round_robin, random_player, search, standings)
from genai30.connect4.minimax import WIN
from genai30.llm.client import ChatClient, LLMError, fake_transport

# Short games that end each way, checked by eye on the drawn board.
ACROSS = [4, 4, 1, 4, 2, 1, 3]  # X: the bottom row, columns 2-5
DOWN = [0, 1, 0, 6, 0, 6, 0]  # X: four in column 1
RISING = [2, 3, 3, 1, 0, 3, 3, 2, 1, 3, 2]  # X: bottom-left up to the right ("/")
FALLING = [2, 2, 0, 3, 0, 1, 0, 0, 1, 1]  # O: top-left down to the right ("\"), so O wins on move 10
DRAW = [int(c) for c in "045255532311254304624014333104251210606666"]  # all 42 cells, nobody has four


def naive_winner(cells):
    """An independent check, by coordinates, that does not use the engine's window table."""
    def at(r, c):
        return cells[r * COLS + c] if 0 <= r < ROWS and 0 <= c < COLS else None

    for r in range(ROWS):
        for c in range(COLS):
            for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
                piece = at(r, c)
                if piece in "XO" and all(at(r + i * dr, c + i * dc) == piece for i in range(4)):
                    return piece
    return None


def random_game(rng):
    """Yield the board after every move of a random game."""
    board = Board()
    while not board.over:
        board = board.drop(rng.choice(board.legal_moves()))
        yield board


def scripted(columns):
    """A player that plays the given columns in order, whatever the board says."""
    moves = iter(columns)
    return lambda board: next(moves)


# ---------------------------------------------------------------- engine


def test_windows_are_69_straight_runs_that_never_wrap_a_row():
    assert len(WINDOWS) == 69  # 24 across + 21 down + 12 + 12 diagonal
    steps = set()
    for window in WINDOWS:
        cells = [divmod(i, COLS) for i in window]
        deltas = {(b[0] - a[0], b[1] - a[1]) for a, b in zip(cells, cells[1:])}
        assert len(deltas) == 1 and len(set(window)) == 4
        steps |= deltas
        assert all(0 <= r < ROWS and 0 <= c < COLS for r, c in cells)
    assert steps == {(0, 1), (1, 0), (1, 1), (1, -1)}


def test_empty_board():
    board = Board()
    assert len(board.cells) == 42 and set(board.cells) == {"."}
    assert board.to_move == "X" and board.winner is None and not board.full and not board.over
    assert board.legal_moves() == (3, 2, 4, 1, 5, 0, 6)  # the middle first
    assert board.moves_played == 0


def test_pieces_fall_to_the_lowest_empty_row_and_players_alternate():
    one = Board().drop(3)
    two = one.drop(3)
    assert one.cells[5 * COLS + 3] == "X" and one.to_move == "O"
    assert two.cells[4 * COLS + 3] == "O" and two.to_move == "X"
    assert two.moves_played == 2


def test_a_board_never_changes():
    board = Board()
    board.drop(0)
    assert board.cells == "." * 42
    with pytest.raises(dataclasses.FrozenInstanceError):
        board.cells = "X" * 42


def test_the_same_pieces_make_the_same_board_whatever_the_move_order():
    assert Board.from_moves([0, 1, 2]) == Board.from_moves([2, 1, 0])
    assert hash(Board.from_moves([0, 1, 2])) == hash(Board.from_moves([2, 1, 0]))


def test_a_full_column_is_closed():
    board = Board.from_moves([0] * 6)
    assert 0 not in board.legal_moves() and len(board.legal_moves()) == 6
    with pytest.raises(IllegalMove, match="column 1 is full"):
        board.drop(0)


@pytest.mark.parametrize("col", [-1, 7, 99, "3", 3.0, None])
def test_a_column_that_does_not_exist_is_refused(col):
    with pytest.raises(IllegalMove, match="does not exist"):
        Board().drop(col)


@pytest.mark.parametrize("moves, winner", [(ACROSS, "X"), (DOWN, "X"), (RISING, "X"), (FALLING, "O")])
def test_four_in_a_row_wins_in_every_direction(moves, winner):
    board = Board.from_moves(moves)
    assert board.winner == winner and board.over
    assert Board.from_moves(moves[:-1]).winner is None  # and not a move earlier


def test_three_in_a_row_is_not_a_win():
    board = Board.from_moves([0, 0, 1, 1, 2])
    assert board.winner is None and not board.over


def test_a_won_game_is_over():
    board = Board.from_moves(DOWN)
    assert board.legal_moves() == ()
    with pytest.raises(IllegalMove, match="over"):
        board.drop(3)


def test_a_full_board_without_four_is_a_draw():
    assert sorted(DRAW) == sorted(list(range(COLS)) * ROWS)  # every column filled exactly once
    board = Board.from_moves(DRAW)
    assert board.full and board.over and board.winner is None and board.legal_moves() == ()
    assert board.moves_played == 42
    assert naive_winner(board.cells) is None


def test_the_winner_shortcut_agrees_with_a_full_scan_and_with_the_naive_check():
    rng = random.Random(0)
    wins = 0
    for _ in range(150):
        for board in random_game(rng):
            assert Board(board.cells).winner == board.winner == naive_winner(board.cells)  # no shortcut vs shortcut
        wins += board.winner is not None
    assert wins > 100  # most random games are won, so the check did see wins


def test_render_and_parse_round_trip():
    board = Board.from_moves(RISING)
    text = board.render(numbers=False)
    assert Board.parse(text) == board
    assert board.render().splitlines()[0] == "1 2 3 4 5 6 7" and len(board.render().splitlines()) == 7
    assert Board.parse("\n".join(" ".join(row.split()) for row in text.splitlines())) == board  # spacing is ignored


@pytest.mark.parametrize("text, message", [
    ("." * 41, "6 rows"),  # one cell short
    ("." * 41 + "Z", "6 rows"),  # a cell that is not X, O or .
    ("O" + "." * 41, "as many X as O"),  # O cannot have moved first
    ("." * 35 + "XX" + "." * 5, "as many X as O"),  # two X and no O
    ("X" + "." * 41, "gap under it"),  # a piece hanging in the top corner
])
def test_parse_refuses_impossible_boards(text, message):
    with pytest.raises(ValueError, match=message):
        Board.parse(text)


# ---------------------------------------------------------------- baselines


TAKE_THE_WIN = """
.......
.......
.......
.......
OOO....
XXX....
"""

MUST_BLOCK = """
.......
.......
.......
.......
......O
XXX...O
"""

DOUBLE_THREAT = """
.......
.......
.......
.......
......O
..XX..O
"""


def test_evaluate_is_zero_sum():
    rng = random.Random(1)
    for _ in range(25):
        for board in random_game(rng):
            assert evaluate(board, "X") == -evaluate(board, "O")


def test_evaluate_likes_the_middle_column():
    assert evaluate(Board.from_moves([3]), "X") > evaluate(Board.from_moves([0]), "X")


def test_evaluate_likes_open_lines_and_dislikes_blocked_ones():
    open_two = Board.parse(DOUBLE_THREAT)  # X X side by side with room on both sides; O has two stacked
    blocked_two = Board.parse(".......\n" * 5 + ".OXXO..")  # the same two X, boxed in by O
    assert evaluate(open_two, "X") > evaluate(blocked_two, "X") > evaluate(blocked_two, "O")


@pytest.mark.parametrize("depth", [1, 2, 3, 4])
def test_minimax_takes_a_win_when_it_has_one(depth):
    col, score = search(Board.parse(TAKE_THE_WIN), depth)
    assert col == 3 and score == WIN + depth - 1  # a win that comes sooner scores higher


@pytest.mark.parametrize("depth", [2, 3, 4])
def test_minimax_blocks_a_win_it_would_otherwise_lose(depth):
    assert search(Board.parse(MUST_BLOCK), depth)[0] == 3


def test_minimax_looks_far_enough_ahead_to_see_a_double_threat():
    board = Board.parse(DOUBLE_THREAT)
    col, score = search(board, 3)
    assert col in (1, 4) and score >= WIN  # three in a row open at both ends: it cannot be stopped
    assert search(board, 2)[1] < WIN  # one move shorter, the win is beyond the horizon


def plain_negamax(board, depth):
    """The same search with no pruning at all: the slow, obviously right version."""
    if board.winner:
        return -(WIN + depth)
    if not board.legal_moves():
        return 0
    if depth == 0:
        return evaluate(board, board.to_move)
    return max(-plain_negamax(board.drop(col), depth - 1) for col in board.legal_moves())


@pytest.mark.parametrize("depth", [1, 2, 3])
def test_pruning_never_changes_the_answer(depth):
    rng = random.Random(depth)
    checked = 0
    for _ in range(8):
        for board in random_game(rng):
            if board.over or board.moves_played % 4:  # a spread of positions, early and late
                continue
            col, score = search(board, depth)
            exact = {c: -plain_negamax(board.drop(c), depth - 1) for c in board.legal_moves()}
            assert score == max(exact.values()) and exact[col] == score
            checked += 1
    assert checked > 20


def test_minimax_is_deterministic():
    board = Board.from_moves([3, 3, 2])
    assert search(board, 4) == search(board, 4)
    assert minimax_player(3)(board) == search(board, 3)[0]


def test_search_refuses_nonsense():
    with pytest.raises(ValueError, match="depth"):
        search(Board(), 0)
    with pytest.raises(ValueError, match="no legal moves"):
        search(Board.from_moves(DOWN), 2)


def test_the_random_player_is_legal_and_reproducible():
    first, second = random_player(7), random_player(7)
    for board in random_game(random.Random(3)):
        if not board.over:  # a finished game has no move to pick
            pick = first(board)
            assert pick == second(board) and pick in board.legal_moves()
    assert len({random_player(s)(Board()) for s in range(30)}) > 3  # and it does vary with the seed


def test_minimax_beats_random_from_both_sides():
    fixtures = play_round_robin({"random": random_player(2), "minimax": minimax_player(3)}, rounds=3)
    table = {s.name: s for s in standings(["random", "minimax"], fixtures)}
    assert len(fixtures) == 6 and table["minimax"].wins == 6 and table["random"].losses == 6
    assert all(f.game.end == "four" for f in fixtures)


# ---------------------------------------------------------------- the LLM player


@pytest.mark.parametrize("reply, expected", [
    ("MOVE: 4", 4),
    ("move: 4", 4),
    ("I will block on the left.\nMOVE: 2", 2),
    ("**MOVE:** 6", 6),
    ("MOVE 3", 3),
    ("The format is MOVE: 1, but here I choose.\nMOVE: 5", 5),  # the last tag counts
    ("4", 4),
    ("Column 4.", 4),
    ("MOVE: 12", 12),  # read as written; the player decides that it is not legal
    ("MOVE: 0", 0),
    ("**4**", 4),
    ("col 4", 4),
    ("3 or 4", None),
    ("I think the middle is best.", None),
    ("I remove 3 pieces", None),  # one number, but inside a sentence
    ("Two in a row, 2 more to go", None),
    ("There are 7 columns.", None),
    ("", None),
    (None, None),
])
def test_parse_move(reply, expected):
    assert parse_move(reply) == expected


def test_describe_shows_the_board_the_piece_and_the_legal_columns():
    text = describe(Board.from_moves([3, 3, 0]))
    assert "You play O" in text and "other player plays X" in text
    assert "1 2 3 4 5 6 7" in text and Board.from_moves([3, 3, 0]).render() in text
    assert "Legal columns: 1, 2, 3, 4, 5, 6, 7." in text
    full = describe(Board.from_moves([0] * 6))
    assert "Legal columns: 2, 3, 4, 5, 6, 7." in full and "You play X" in full


def replying(*replies):
    """A model that answers with the given replies in order, and remembers each request."""
    seen, queue = [], iter(replies)

    def transport(url, headers, payload):
        seen.append(copy.deepcopy(payload))  # the player keeps appending to its message list; keep what was sent
        return {"choices": [{"message": {"content": next(queue)}}]}

    return ChatClient("ollama", transport=transport), seen


def test_the_player_sends_the_rules_and_the_board_and_returns_a_zero_based_column():
    client, seen = replying("Middle looks good.\nMOVE: 4")
    assert llm_player(client)(Board()) == 3
    system, user = seen[0]["messages"]
    assert system["role"] == "system" and "Connect Four" in system["content"] and "MOVE:" in system["content"]
    assert user == {"role": "user", "content": describe(Board())}
    assert len(seen) == 1


def test_an_unusable_reply_is_sent_back_with_the_reason():
    client, seen = replying("I like the middle.", "MOVE: 9", "MOVE: 2")
    assert llm_player(client)(Board()) == 1 and len(seen) == 3
    third = seen[2]["messages"]
    assert [m["role"] for m in third] == ["system", "user", "assistant", "user", "assistant", "user"]
    assert "could not find a column number" in third[3]["content"]
    assert "column 9 is not a legal move" in third[5]["content"] and "Legal columns: 1, 2, 3, 4, 5, 6, 7" in third[5]["content"]
    assert third[2]["content"] == "I like the middle." and third[4]["content"] == "MOVE: 9"


def test_a_full_column_is_not_a_legal_answer():
    client, seen = replying("MOVE: 1", "MOVE: 7")
    assert llm_player(client)(Board.from_moves([0] * 6)) == 6
    assert "column 1 is not a legal move" in seen[1]["messages"][-1]["content"]


@pytest.mark.parametrize("retries", [0, 1, 4])
def test_the_player_gives_up_after_its_retries(retries):
    client, seen = replying(*["MOVE: 1"] * 10)
    with pytest.raises(IllegalMove, match="no legal move after") as err:
        llm_player(client, retries=retries)(Board.from_moves([0] * 6))
    assert len(seen) == retries + 1 and "MOVE: 1" in str(err.value)


def test_a_null_reply_is_an_unusable_reply_not_a_crash():
    client, seen = replying(None, "MOVE: 3")
    assert llm_player(client)(Board()) == 2 and len(seen) == 2


def test_a_failing_server_is_not_counted_as_a_bad_move():
    def down(url, headers, payload):
        raise LLMError("server down")

    with pytest.raises(LLMError):
        llm_player(ChatClient("ollama", transport=down))(Board())


def test_options_reach_every_request():
    client, seen = replying("nope", "MOVE: 1")
    llm_player(client, temperature=0)(Board())
    assert [p["temperature"] for p in seen] == [0, 0]


# ---------------------------------------------------------------- games and standings


def test_play_game_records_the_moves_and_the_winner():
    game = play_game(scripted([0, 0, 0, 0]), scripted([1, 1, 1]))
    assert game == Game((0, 1, 0, 1, 0, 1, 0), "X", "four")
    assert game.summary() == "X won with four in a row in 7 moves"


def test_each_player_is_asked_in_turn_with_the_board_it_must_answer():
    seen = []

    def spy(name, then):
        def player(board):
            seen.append((name, board.to_move, board.moves_played))
            return then(board)
        return player

    play_game(spy("x", lambda b: 0), spy("o", lambda b: 1))
    assert seen[:4] == [("x", "X", 0), ("o", "O", 1), ("x", "X", 2), ("o", "O", 3)]


def test_a_full_board_is_a_draw():
    game = play_game(scripted(DRAW[0::2]), scripted(DRAW[1::2]))
    assert game.end == "full" and game.winner is None and len(game.moves) == 42
    assert game.summary() == "draw, the board is full (42 moves)"


def test_an_illegal_move_forfeits_the_game():
    game = play_game(lambda b: 0, lambda b: 0)  # both stack column 1 without making four, until it is full
    assert game.end == "forfeit" and game.winner == "O" and len(game.moves) == 6
    assert game.note == "X forfeited: column 1 is full"
    assert game.summary() == "O won, X forfeited: column 1 is full (after 6 moves)"


def test_a_move_that_is_not_a_column_forfeits_too():
    game = play_game(lambda b: 3, lambda b: None)
    assert (game.end, game.winner, game.moves) == ("forfeit", "X", (3,)) and "None" in game.note


def test_a_player_may_forfeit_by_raising():
    def refuses(board):
        raise IllegalMove("no legal move after 3 tries")

    game = play_game(minimax_player(1), refuses)
    assert (game.end, game.winner, len(game.moves)) == ("forfeit", "X", 1)
    assert game.note == "O forfeited: no legal move after 3 tries"


@pytest.mark.parametrize("failure", [LLMError("HTTP 429"), OSError("connection reset")])
def test_a_failed_model_call_leaves_the_game_unplayed(failure):
    def fails(board):
        raise failure

    game = play_game(random_player(0), fails)
    assert game.end == "error" and game.winner is None and len(game.moves) == 1
    assert "O could not move" in game.note and game.summary().startswith("not played: O could not move")


def test_a_bug_in_a_player_is_not_hidden():
    with pytest.raises(ZeroDivisionError):
        play_game(lambda b: 1 / 0, random_player(0))


def test_a_round_robin_plays_every_ordered_pair():
    players = {"a": random_player(1), "b": random_player(2), "c": random_player(3)}
    reported = []
    fixtures = play_round_robin(players, rounds=2, on_game=reported.append)
    assert reported == fixtures and len(fixtures) == 12
    pairs = [(f.x, f.o) for f in fixtures]
    assert sorted(set(pairs)) == [(x, o) for x in "abc" for o in "abc" if x != o]
    assert all(pairs.count(p) == 2 for p in set(pairs))
    assert all(isinstance(f, Fixture) for f in fixtures)


def test_a_round_robin_needs_two_players():
    with pytest.raises(ValueError, match="at least two"):
        play_round_robin({"only": random_player(1)})


def game(winner, end="four", moves=()):
    return Game(tuple(moves), winner, end)


def test_standings_count_wins_draws_losses_and_forfeits():
    fixtures = [
        Fixture("a", "b", game("X")),                # a beats b
        Fixture("b", "a", game(None, "full")),       # draw
        Fixture("a", "c", game("O", "forfeit")),     # c wins because a forfeited
        Fixture("c", "b", game("X")),                # c beats b
        Fixture("b", "c", game(None, "error")),      # not played: in nobody's record
    ]
    table = standings(["a", "b", "c"], fixtures)
    assert [(s.name, s.wins, s.draws, s.losses, s.forfeits, s.points) for s in table] == [
        ("c", 2, 0, 0, 0, 2.0),
        ("a", 1, 1, 1, 1, 1.5),
        ("b", 0, 1, 2, 0, 0.5),
    ]
    assert sum(s.games for s in table) == 8  # four played games, two players each
    assert sum(s.wins for s in table) == sum(s.losses for s in table)


def test_standings_break_ties_by_wins_then_name():
    fixtures = [Fixture("z", "y", game(None, "full")), Fixture("y", "z", game(None, "full")),
                Fixture("x", "w", game("X")), Fixture("w", "x", game("X"))]  # x and w: one win, one loss each
    table = standings(["z", "y", "x", "w"], fixtures)
    assert [s.points for s in table] == [1.0] * 4  # all level on points
    assert [s.name for s in table] == ["w", "x", "y", "z"]  # more wins first, then the name
    assert Standing("n", wins=1, draws=1).points == 1.5


def test_format_standings_lines_up():
    table = [Standing("minimax:3", wins=3, draws=1, losses=0), Standing("random", wins=0, draws=1, losses=3, forfeits=2)]
    lines = format_standings(table).splitlines()
    assert lines[0].split() == ["Player", "Games", "Won", "Drawn", "Lost", "Forfeits", "Points"]
    assert lines[2].split() == ["minimax:3", "4", "3", "1", "0", "0", "3.5"]
    assert lines[3].split() == ["random", "4", "0", "1", "3", "2", "0.5"]
    assert len({len(line.rstrip()) for line in lines}) == 1 and set(lines[1]) == {"-", " "}


def first_legal_column(url, headers, payload):
    """A stand-in model that reads the prompt's own "Legal columns" line and plays the first one."""
    first = re.search(r"Legal columns: (\d+)", payload["messages"][-1]["content"]).group(1)
    return {"choices": [{"message": {"content": f"Left-most it is.\nMOVE: {first}"}}]}


def test_a_scripted_model_plays_whole_games_through_the_real_prompt():
    players = {"left": llm_player(ChatClient("ollama", transport=first_legal_column)), "minimax": minimax_player(2)}
    fixtures = play_round_robin(players)
    assert len(fixtures) == 2 and all(f.game.end in ("four", "full") for f in fixtures)
    table = {s.name: s for s in standings(list(players), fixtures)}
    assert table["minimax"].wins == 2  # a left-to-right player is easy to beat; this checks the plumbing, not a model


# ---------------------------------------------------------------- command line


def test_the_command_line_prints_a_table_and_one_line_per_game(capsys):
    assert cli.main(["random", "minimax:2", "--seed", "4"]) == 0
    out, err = capsys.readouterr()
    assert out.splitlines()[0].split()[:2] == ["Player", "Games"]
    assert {line.split()[0] for line in out.splitlines()[2:]} == {"random", "minimax:2"}
    assert len(err.strip().splitlines()) == 2
    assert "random (X) vs minimax:2 (O):" in err and "minimax:2 (X) vs random (O):" in err


def test_moves_adds_the_move_list_and_the_final_board(capsys):
    assert cli.main(["random", "minimax:1", "--rounds", "1", "--seed", "1", "--moves"]) == 0
    err = capsys.readouterr().err
    assert err.count("  moves: ") == 2
    assert err.count(". . . . . . .") >= 2  # the board is drawn under each game


@pytest.mark.parametrize("argv, message", [
    (["random", "random"], "once"),
    (["random"], "at least two"),
    (["random", "minimax:0"], "depth of 1 or more"),
    (["random", "minimax:deep"], "depth of 1 or more"),
    (["random", "minimax:3", "--rounds", "0"], "--rounds"),
    (["random", "nosuchprovider:m"], "unknown provider"),
])
def test_bad_input_fails_before_any_game_is_played(argv, message, capsys):
    assert cli.main(argv) == 1
    err = capsys.readouterr().err
    assert err.startswith("failed:") and message in err and " vs " not in err


def test_a_model_without_a_key_is_a_clean_failure(monkeypatch, capsys):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert cli.main(["random", "openai:some-model"]) == 1
    assert "missing API key" in capsys.readouterr().err


def test_a_spec_with_a_model_reaches_the_client_with_its_options(monkeypatch, capsys):
    seen = []

    def transport(url, headers, payload):
        seen.append(payload)
        return {"choices": [{"message": {"content": "MOVE: 1"}}]}

    monkeypatch.setattr(cli, "ChatClient", lambda provider, model=None: ChatClient(provider, model, transport=transport))
    assert cli.main(["minimax:1", "ollama:tiny-model:1b", "--temperature", "0.2"]) == 0
    assert seen and all(p["model"] == "tiny-model:1b" and p["temperature"] == 0.2 for p in seen)
    assert "ollama:tiny-model:1b" in capsys.readouterr().out  # only the first colon splits provider from model


def test_a_dead_model_server_is_reported_not_scored(monkeypatch, capsys):
    def down(url, headers, payload):
        raise LLMError("server down")

    monkeypatch.setattr(cli, "ChatClient", lambda provider, model=None: ChatClient(provider, model, transport=down))
    assert cli.main(["minimax:1", "ollama:m"]) == 0
    out, err = capsys.readouterr()
    assert "not played" in err and "2 game(s) not played" in err
    assert [line.split()[1] for line in out.splitlines()[2:]] == ["0", "0"]  # nobody's record changed
