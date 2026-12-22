# Islamic Star Pattern Generator

This is a program to generate the type of star patterns common in Islamic art,
[using Craig S. Kaplan's algorithm](
https://cs.uwaterloo.ca/~csk/publications/Papers/kaplan_2005.pdf).
The idea is, given a tiling of polygons (such as squares, triangles, etc.), we
can create star patterns by generating several rays from each side of an
individual tile, and draw segments based on where they intersect.

Originally, this started as a side project I worked on in my spare time, which I
then decided to turn into my final project for one of my university classes.
As of now, I work on this on and off, depending on when I feel like it.

## Usage

`uv` is the primary way to run this program:

```sh
uv run main.py
```

When ran, the program will open a window with the preview, and a console input
for commands to send. Here are the commands that can be used.

| Option / Alias            | Description                                    |
|---------------------------|------------------------------------------------|
| tiling / t <name>         | Base tiling: regular_square, right_triangle,   |
|                           | regular_triangle, regular_hexagon.             |
| angle degrees / ad <deg>  | Ray angle for each side of a tile.             |
| angle degrees range / adr | Cycle angles from <start> to <end> by 5 deg.   |
|  <start> <end>            |                                                |
| delta / d <offset>        | Optional offset applied to generated rays.     |
| steps / st <n>            | Recursive passes; prior output feeds next step.|
| intersections / i <n>     | Max intersections per ray; adds variation.     |
| range / ra <x> <y>        | Overall pattern size.                          |
| view <stars/tiles/rays>   | Debug toggle for rendered elements.            |
| reset / re                | Reset all parameters.                          |

Note: Stepping is currently bugged due to the current migration from the old
handwritten vector math library (based on `Decimal`) to Numpy. Commit `b3e9e2f9`
is the last commit before the Numpy refactor, for those that wish to use the
program in a more "functional" state.

## Algorithm Details

Kaplan's algorithm works by first going through each tile in a particular
tiling. For each side of the tile, two rays are created some angle away from the
side. Where two rays meet (given they're not from the same pair, and neither ray
has been used already), the algorithm draws from the origin of the rays to the
point they meet. Finally, the original tiling is removed, and all that is left
is the star pattern.

There is much more that can be done beyond the basic algorithm (see
[Kaplan's lecture on the algorithm](https://youtu.be/FBn6VgoF3fE)), but for the
most part, they are mostly adjustments to the parameters of the algorithm, such
as:

- The underlying tiling used (perhaps the biggest influence on the final
  pattern).
- Angle rays are created at.
- Offset of those rays.
- The amount of intersections allowed for each ray before it is considered
  exhausted.
- Recursion (which, as far as I know, was not explored in the original paper,
  but was an idea I had while working on this project).
