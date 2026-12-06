"""Run search on an implicit grid using the example Rust extension."""

from rxgraph_hop_budget import find_implicit_path

Point = tuple[int, int]


def main() -> None:
    start = (1_000_000, 1_000_000)
    goal = (start[0] + 2, start[1] + 1)
    wall = (start[0] + 1, start[1])
    queries: list[Point] = []

    def neighbors(point: Point) -> list[Point]:
        queries.append(point)
        x, y = point
        return [neighbor for neighbor in ((x + 1, y), (x, y + 1)) if neighbor != wall]

    path = find_implicit_path(neighbors, start, goal, max_depth=6)
    assert path == [start, (start[0], goal[1]), (wall[0], goal[1]), goal]
    assert len(queries) == len(set(queries)) == 3
    print(f"{path} ({len(queries)} neighbor queries)")


if __name__ == "__main__":
    main()
