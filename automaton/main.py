import cv2
import sys

from processing import render_quantized, quantize
from automata import Automaton, CyclicRule


def main(path: str):
    states = 8
    threshold = 2
    image = cv2.imread(path)

    seed = quantize(image, states)
    out = render_quantized(seed, states)
    cv2.imwrite("out.png", out)
    height, width, _ = image.shape

    rule = CyclicRule(states, threshold)
    b = Automaton(width, height, rule, seed[:, :, 0])
    g = Automaton(width, height, rule, seed[:, :, 1])
    r = Automaton(width, height, rule, seed[:, :, 2])

    while True:
        print("iterating")
        b.step()
        print("iterating")
        g.step()
        print("iterating")
        r.step()

        b_img = render_quantized(b.grid, states)
        g_img = render_quantized(g.grid, states)
        r_img = render_quantized(r.grid, states)

        # Merge channels
        frame = cv2.merge([b_img, g_img, r_img])

        print("showing")
        # Show result
        cv2.imshow("Automaton", frame)

        # exit on ESC
        if cv2.waitKey(1) & 0xFF == 27:
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    print(sys.argv)
    main(sys.argv[1])
