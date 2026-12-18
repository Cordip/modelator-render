// SPDX-License-Identifier: MIT OR Apache-2.0
//! Modelator Mono, an original outline typeface for CAD annotations.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FontWeight {
    Regular,
    Bold,
}

const ADVANCE_RATIO: f32 = 0.62;

// One em is 1000 units. Each cell runs from 0 to 620, with the cap at y=0,
// x-height at 190 and baseline at 720. Round letters extend past the flats.
// Outer contours run clockwise in screen space, counters run anticlockwise.
#[derive(Default)]
struct Outline {
    edges: Vec<[f32; 4]>,
    first: (f32, f32),
    last: (f32, f32),
}

impl Outline {
    // Starting the next contour implicitly closes the previous one.
    fn start(&mut self, x: i32, y: i32) {
        self.close();
        self.first = (x as f32, y as f32);
        self.last = self.first;
    }

    fn close(&mut self) {
        self.edge(self.first.0, self.first.1);
    }

    fn edge(&mut self, x: f32, y: f32) {
        let (x0, y0) = self.last;
        if y != y0 {
            self.edges.push([x0, y0, x, y]);
        }
        self.last = (x, y);
    }

    fn line(&mut self, x: i32, y: i32) {
        self.edge(x as f32, y as f32);
    }

    fn curve(&mut self, ax: i32, ay: i32, bx: i32, by: i32, x: i32, y: i32) {
        let (x0, y0) = self.last;
        let (ax, ay) = (ax as f32, ay as f32);
        let (bx, by) = (bx as f32, by as f32);
        for i in 1..=8 {
            let t = i as f32 / 8.0;
            let u = 1.0 - t;
            let a = u * u * u;
            let b = 3.0 * u * u * t;
            let c = 3.0 * u * t * t;
            let d = t * t * t;
            self.edge(
                a * x0 + b * ax + c * bx + d * x as f32,
                a * y0 + b * ay + c * by + d * y as f32,
            );
        }
    }

    fn poly(&mut self, points: &[(i32, i32)]) {
        self.start(points[0].0, points[0].1);
        for &(x, y) in &points[1..] {
            self.line(x, y);
        }
    }

    fn rect(&mut self, l: i32, t: i32, r: i32, b: i32) {
        self.poly(&[(l, t), (r, t), (r, b), (l, b)]);
    }

    fn oval(&mut self, l: i32, t: i32, r: i32, b: i32) {
        let x = (l + r) / 2;
        let y = (t + b) / 2;
        let dx = (r - l) * 28 / 100;
        let dy = (b - t) * 28 / 100;
        self.start(x, t);
        self.curve(x + dx, t, r, y - dy, r, y);
        self.curve(r, y + dy, x + dx, b, x, b);
        self.curve(x - dx, b, l, y + dy, l, y);
        self.curve(l, y - dy, x - dx, t, x, t);
    }

    fn hole(&mut self, l: i32, t: i32, r: i32, b: i32) {
        self.oval(r, t, l, b);
    }

    // Long straight sides and continuous shoulders keep the bowls open.
    fn bowl(&mut self, l: i32, t: i32, r: i32, b: i32, shoulder: i32) {
        let x = (l + r) / 2;
        let dx = (r - l) * 32 / 100;
        let dy = shoulder * 63 / 100;
        self.start(x, t);
        self.curve(x + dx, t, r, t + shoulder - dy, r, t + shoulder);
        self.line(r, b - shoulder);
        self.curve(r, b - shoulder + dy, x + dx, b, x, b);
        self.curve(x - dx, b, l, b - shoulder + dy, l, b - shoulder);
        self.line(l, t + shoulder);
        self.curve(l, t + shoulder - dy, x - dx, t, x, t);
    }
}

fn digits(p: &mut Outline, ch: char, v: i32, h: i32, size: f32) {
    match ch {
        '0' => {
            p.bowl(72, -10, 548, 730, 303);
            p.bowl(548 - v, h - 10, 72 + v, 730 - h, 303 - h);
            // At ruler sizes the diagonal would divide an already narrow aperture.
            if size > 18.0 {
                let d = v * 9 / 20;
                p.poly(&[
                    (133, 554 - d),
                    (487, 166 - d),
                    (487, 166 + d),
                    (133, 554 + d),
                ]);
            } else if size >= 13.0 {
                let d = v / 3 + 10;
                p.oval(310 - d, 360 - d, 310 + d, 360 + d);
            }
        }
        '1' => {
            let r = 360 + v / 2;
            p.poly(&[
                (92, 157),
                (r - v + 12, 0),
                (r, 0),
                (r, 720),
                (r - v, 720),
                (r - v, h + 19),
                (92, 157 + h + 18),
            ]);
            p.rect(95, 720 - h, 542, 720);
        }
        '2' => {
            p.start(65, 145);
            p.curve(107, 48, 193, -10, 314, -10);
            p.curve(450, -10, 539, 69, 539, 195);
            p.curve(539, 294, 493, 356, 404, 445);
            p.line(73 + v * 4 / 3, 720 - h);
            p.line(551, 720 - h);
            p.line(551, 720);
            p.line(73, 720);
            p.line(73, 720 - h);
            p.line(404 - v * 3 / 4, 445 - v * 2 / 3);
            p.curve(462 - v * 3 / 4, 328 - v / 4, 539 - v, 264, 539 - v, 200);
            p.curve(539 - v, 119, 399 - v / 2, h - 10, 310, h - 10);
            p.curve(227, h - 10, 176, 83 + h / 2, 65 + v * 4 / 5, 145 + h / 2);
        }
        '3' => {
            p.start(67, 117);
            p.curve(124, 32, 203, -10, 314, -10);
            p.curve(451, -10, 532, 61, 532, 177);
            p.curve(532, 258, 489, 316, 413, 340);
            p.curve(500, 360, 551, 423, 551, 514);
            p.curve(551, 647, 456, 730, 304, 730);
            p.curve(188, 730, 101, 683, 49, 595);
            p.line(49 + v * 4 / 5, 595 - h / 2);
            p.curve(166, 619 - h / 3, 231, 730 - h, 303, 730 - h);
            p.curve(405 - v / 3, 730 - h, 551 - v, 603, 551 - v, 515);
            p.curve(551 - v, 431, 405 - v / 3, 344 + h / 2, 297, 344 + h / 2);
            p.line(213, 344 + h / 2);
            p.line(213, 344 - h / 2);
            p.line(292, 344 - h / 2);
            p.curve(388 - v / 3, 344 - h / 2, 532 - v, 259, 532 - v, 185);
            p.curve(532 - v, 113, 392 - v / 3, h - 10, 310, h - 10);
            p.curve(242, h - 10, 196, 86 + h / 2, 67 + v * 4 / 5, 117 + h / 2);
        }
        '4' => {
            p.poly(&[
                (314, 0),
                (314 + v + 6, 0),
                (42 + v + 10, 473),
                (578, 473),
                (578, 473 + h),
                (42, 473 + h),
                (42, 473),
            ]);
            p.rect(478 - v, 244, 478, 720);
        }
        '5' => {
            p.start(108, 0);
            p.line(517, 0);
            p.line(517, h);
            p.line(108 + v - 6, h);
            p.line(96 + v, 293);
            p.curve(201 + v / 2, 270, 275, 253, 327, 253);
            p.curve(462, 253, 548, 343, 548, 482);
            p.curve(548, 632, 453, 730, 305, 730);
            p.curve(193, 730, 109, 686, 52, 598);
            p.line(52 + v * 4 / 5, 598 - h / 2);
            p.curve(179, 614 - h / 5, 236, 730 - h, 302, 730 - h);
            p.curve(405 - v / 3, 730 - h, 548 - v, 588, 548 - v, 484);
            p.curve(548 - v, 386, 405 - v / 3, 253 + h, 308, 253 + h);
            p.curve(249, 253 + h, 209, 272 + h, 162, 315 + h);
            p.line(86, 308 + h * 4 / 5);
        }
        '6' | '9' => {
            p.start(517, 88);
            p.line(517 - v * 3 / 4, 88 + h * 2 / 3);
            p.curve(399 - v / 3, 104 + h / 4, 378, h - 10, 322, h - 10);
            p.curve(210 + v / 3, h - 10, 68 + v, 175 + h / 2, 68 + v, 361);
            p.curve(208 + v / 3, 298, 267, 269, 343, 269);
            p.curve(471, 269, 553, 357, 553, 494);
            p.curve(553, 633, 460, 730, 314, 730);
            p.curve(151, 730, 68, 617, 68, 402);
            p.line(68, 345);
            p.curve(68, 118, 166, -10, 327, -10);
            p.curve(411, -10, 477, 26, 517, 88);
            p.hole(68 + v, 269 + h - 9, 553 - v, 730 - h + 2);
        }
        '7' => p.poly(&[
            (65, 0),
            (554, 0),
            (554, h),
            (274, 720),
            (261 - v, 720),
            (544 - v, h),
            (65, h),
        ]),
        '8' => {
            p.start(310, -10);
            p.curve(448, -10, 536, 64, 536, 179);
            p.curve(536, 251, 498, 309, 431, 340);
            p.curve(515, 373, 559, 431, 559, 515);
            p.curve(559, 645, 461, 730, 310, 730);
            p.curve(159, 730, 61, 645, 61, 515);
            p.curve(61, 431, 105, 373, 189, 340);
            p.curve(122, 309, 84, 251, 84, 179);
            p.curve(84, 64, 172, -10, 310, -10);
            let d = v * 9 / 10;
            p.hole(84 + d, h - 15, 536 - d, 342 - h / 2);
            p.hole(61 + v, 342 + h / 2, 559 - v, 735 - h);
        }
        _ => unreachable!(),
    }
}

fn capitals(p: &mut Outline, ch: char, v: i32, h: i32) {
    match ch {
        'A' => {
            let d = v + 5;
            let a = 310 - v * 2 / 3;
            p.poly(&[
                (a, 0),
                (620 - a, 0),
                (602, 720),
                (602 - d, 720),
                (310, h + 6),
                (18 + d, 720),
                (18, 720),
            ]);
            p.rect(145, 455, 475, 455 + h);
        }
        'B' => {
            p.start(86, 0);
            p.line(321, 0);
            p.curve(460, 0, 537, 67, 537, 182);
            p.curve(537, 262, 494, 316, 425, 337);
            p.curve(509, 357, 560, 418, 560, 513);
            p.curve(560, 640, 474, 720, 330, 720);
            p.line(86, 720);
            let l = 86 + v;
            p.start(l, h);
            p.line(l, 341 - h / 2);
            p.line(319, 341 - h / 2);
            p.curve(402 - v / 3, 341 - h / 2, 537 - v, 260, 537 - v, 187);
            p.curve(537 - v, 111, 406 - v / 3, h, 319, h);
            p.start(l, 341 + h / 2);
            p.line(l, 720 - h);
            p.line(330, 720 - h);
            p.curve(416 - v / 3, 720 - h, 560 - v, 591, 560 - v, 511);
            p.curve(560 - v, 425, 418 - v / 3, 341 + h / 2, 330, 341 + h / 2);
        }
        'C' | 'G' => {
            p.start(568, 159);
            p.line(568 - v + 6, 159 + h / 3);
            p.curve(450 - v / 3, 114 + h / 4, 403, h - 10, 321, h - 10);
            p.curve(215 + v / 3, h - 10, 69 + v, 147 + h / 3, 69 + v, 287);
            p.line(69 + v, 433);
            p.curve(69 + v, 573 - h / 3, 215 + v / 3, 730 - h, 321, 730 - h);
            if ch == 'C' {
                p.curve(
                    403,
                    730 - h,
                    450 - v / 3,
                    606 - h / 4,
                    568 - v + 6,
                    561 - h / 3,
                );
                p.line(568, 561);
                p.curve(535, 673, 450, 730, 318, 730);
            } else {
                p.curve(418 - v / 3, 730 - h, 555 - v, 590 - h / 4, 555 - v, 483);
                p.line(555 - v, 352 + h);
                p.line(309, 352 + h);
                p.line(309, 352);
                p.line(555, 352);
                p.line(555, 480);
                p.curve(555, 637, 466, 730, 318, 730);
            }
            p.curve(158, 730, 69, 628, 69, 439);
            p.line(69, 281);
            p.curve(69, 92, 158, -10, 318, -10);
            p.curve(450, -10, 535, 47, 568, 159);
        }
        'D' => {
            p.start(83, 0);
            p.line(284, 0);
            p.curve(467, 0, 558, 99, 558, 296);
            p.line(558, 424);
            p.curve(558, 621, 467, 720, 284, 720);
            p.line(83, 720);
            p.start(83 + v, h);
            p.line(83 + v, 720 - h);
            p.line(280, 720 - h);
            p.curve(409 - v / 3, 720 - h, 558 - v, 573 - h / 3, 558 - v, 418);
            p.line(558 - v, 302);
            p.curve(558 - v, 147 + h / 3, 409 - v / 3, h, 280, h);
        }
        'E' | 'F' => {
            let l = if ch == 'E' { 92 } else { 105 };
            p.rect(l, 0, l + v, 720);
            p.rect(l, 0, 550, h);
            let y = if ch == 'E' { 342 } else { 367 };
            p.rect(l, y - h / 2, 495, y + h / 2);
            if ch == 'E' {
                p.rect(l, 720 - h, 554, 720);
            }
        }
        'H' => {
            p.rect(73, 0, 73 + v, 720);
            p.rect(547 - v, 0, 547, 720);
            p.rect(73, 345 - h / 2, 547, 345 + h / 2);
        }
        'I' => {
            p.rect(310 - v / 2, 0, 310 + v / 2, 720);
            p.rect(102, 0, 518, h);
            p.rect(102, 720 - h, 518, 720);
        }
        'J' => {
            p.start(127, 0);
            p.line(517, 0);
            p.line(517, 498);
            p.curve(517, 647, 433, 730, 289, 730);
            p.curve(150, 730, 67, 654, 53, 523);
            p.line(53 + v, 512);
            p.curve(152 + v * 2 / 3, 606 - h / 4, 211, 730 - h, 288, 730 - h);
            p.curve(382 - v / 3, 730 - h, 517 - v, 598, 517 - v, 494);
            p.line(517 - v, h);
            p.line(127, h);
        }
        'K' | 'k' => {
            let (top, t, y) = if ch == 'k' {
                (-24, 190, 396)
            } else {
                (0, 0, 277)
            };
            let l = 80 + v;
            let d = v * 7 / 6;
            p.poly(&[
                (80, top),
                (l, top),
                (l, t + (563 - d - l) * (y - t) / 227),
                (563 - d, t),
                (563, t),
                (336, y),
                (589, 720),
                (589 - d, 720),
                (336 - v * 2 / 3, y + v * 2 / 3),
                (l, t + (563 - l) * (y - t) / 227),
                (l, 720),
                (80, 720),
            ]);
        }
        'L' => {
            p.rect(109, 0, 109 + v, 720);
            p.rect(109, 720 - h, 561, 720);
        }
        'M' => {
            let d = v * 5 / 6;
            p.poly(&[
                (48, 0),
                (48 + v, 0),
                (310, 348 - v / 2),
                (572 - v, 0),
                (572, 0),
                (572, 720),
                (572 - d, 720),
                (572 - d, 122 + v / 2),
                (310 + d / 2, 480),
                (310 - d / 2, 480),
                (48 + d, 122 + v / 2),
                (48 + d, 720),
                (48, 720),
            ]);
        }
        'N' => {
            let d = v * 9 / 10;
            let y = 755 - v * 9 / 4;
            p.poly(&[
                (73, 0),
                (73 + v, 0),
                (547 - d, y),
                (547 - d, 0),
                (547, 0),
                (547, 720),
                (547 - v, 720),
                (73 + d, 720 - y),
                (73 + d, 720),
                (73, 720),
            ]);
        }
        'O' | 'Q' => {
            p.bowl(62, -10, 558, 730, 271);
            p.bowl(558 - v, h - 10, 62 + v, 730 - h, 271 - h);
            if ch == 'Q' {
                p.poly(&[
                    (308 - v / 2, 489),
                    (308 + v / 2, 489),
                    (572, 831),
                    (572 - v, 831),
                ]);
            }
        }
        'P' | 'R' => {
            let b = if ch == 'P' { 451 } else { 415 };
            p.start(82, 0);
            p.line(333, 0);
            p.curve(475, 0, 558, 73, 558, b / 2);
            p.curve(558, b - 73, 475, b, 333, b);
            p.line(82 + v, b);
            p.line(82 + v, 720);
            p.line(82, 720);
            p.start(82 + v, h);
            p.line(82 + v, b - h);
            p.line(328, b - h);
            p.curve(416 - v / 3, b - h, 558 - v, b - 118, 558 - v, b / 2);
            p.curve(558 - v, 118, 416 - v / 3, h, 328, h);
            if ch == 'R' {
                p.poly(&[(268, 393), (270 + v, 366), (583, 720), (574 - v, 720)]);
            }
        }
        'T' => {
            p.rect(42, 0, 578, h);
            p.rect(310 - v / 2, 0, 310 + v / 2, 720);
        }
        'U' => {
            p.start(73, 0);
            p.line(73 + v, 0);
            p.line(73 + v, 485);
            p.curve(73 + v, 594 - h / 3, 214 + v / 3, 730 - h, 310, 730 - h);
            p.curve(406 - v / 3, 730 - h, 547 - v, 594 - h / 3, 547 - v, 485);
            p.line(547 - v, 0);
            p.line(547, 0);
            p.line(547, 490);
            p.curve(547, 646, 461, 730, 310, 730);
            p.curve(159, 730, 73, 646, 73, 490);
        }
        'V' | 'v' => {
            let top = if ch == 'V' { 0 } else { 190 };
            let d = v + 5;
            let a = 310 - v * 2 / 3;
            p.poly(&[
                (28, top),
                (28 + d, top),
                (310, 712 - h),
                (592 - d, top),
                (592, top),
                (620 - a, 720),
                (a, 720),
            ]);
        }
        'W' | 'w' => {
            let top = if ch == 'W' { 0 } else { 190 };
            let d = v * 4 / 5;
            let y = if ch == 'W' { 234 } else { 286 };
            p.poly(&[
                (23, top),
                (23 + d, top),
                (161 + d / 4, 592 - h / 2),
                (310 - d / 2, y),
                (310 + d / 2, y),
                (459 - d / 4, 592 - h / 2),
                (597 - d, top),
                (597, top),
                (499, 720),
                (515 - v, 720),
                (310, y + 114 + h / 2),
                (105 + v, 720),
                (121, 720),
            ]);
        }
        'X' | 'x' => {
            let t = if ch == 'X' { 0 } else { 190 };
            let d = v * 7 / 6;
            p.poly(&[(49, t), (49 + d, t), (583, 720), (583 - d, 720)]);
            p.poly(&[(571 - d, t), (571, t), (37 + d, 720), (37, 720)]);
        }
        'Y' => {
            p.poly(&[
                (24, 0),
                (32 + v, 0),
                (310, 358 - v / 3),
                (588 - v, 0),
                (596, 0),
                (310 + v / 2, 437),
                (310 + v / 2, 720),
                (310 - v / 2, 720),
                (310 - v / 2, 437),
            ]);
        }
        'Z' | 'z' => {
            let t = if ch == 'Z' { 0 } else { 190 };
            let d = v + 10;
            p.poly(&[
                (74, t),
                (547, t),
                (547, t + h),
                (78 + d, 720 - h),
                (555, 720 - h),
                (555, 720),
                (65, 720),
                (65, 720 - h),
                (535 - d, t + h),
                (74, t + h),
            ]);
        }
        _ => unreachable!(),
    }
}

// The spine is slightly steeper and heavier than the two horizontal extrema.
fn s_shape(p: &mut Outline, ch: char, v: i32, h: i32) {
    let (top, bottom) = match ch {
        's' => (180, 730),
        '$' => (41, 679),
        _ => (-10, 730),
    };
    let mid = (top + bottom) / 2;
    let a = (bottom - top) / 4;
    let d = h * 11 / 20;
    p.start(550, top + a * 2 / 3);
    p.line(550 - v * 4 / 5, top + a * 2 / 3 + h / 2);
    p.curve(426, top + h + 19, 375, top + h, 308, top + h);
    p.curve(
        218 + v / 3,
        top + h,
        78 + v,
        top + (a + h) / 2,
        78 + v,
        top + a + 4,
    );
    p.curve(78 + v, mid - d - 42, 234, mid - d - 26, 315, mid - d - 5);
    p.line(370, mid - d + 9);
    p.curve(493, mid - d + 40, 558, mid + 47, 558, bottom - a - 10);
    p.curve(558, bottom - 72, 460, bottom, 305, bottom);
    p.curve(183, bottom, 95, bottom - 48, 46, bottom - a * 3 / 4);
    p.line(46 + v * 4 / 5, bottom - a * 3 / 4 - h / 2);
    p.curve(177, bottom - h - 28, 233, bottom - h, 307, bottom - h);
    p.curve(
        415 - v / 3,
        bottom - h,
        558 - v,
        bottom - (a + h) / 2,
        558 - v,
        bottom - a - 7,
    );
    p.curve(558 - v, mid + d + 48, 392, mid + d + 28, 312, mid + d + 7);
    p.line(245, mid + d - 10);
    p.curve(129, mid + d - 39, 78, mid - 62, 78, top + a + 5);
    p.curve(78, top + 73, 169, top, 311, top);
    p.curve(421, top, 501, top + 43, 550, top + a * 2 / 3);
    if ch == '$' {
        p.rect(310 - h / 2, -38, 310 + h / 2, top + h);
        p.rect(310 - h / 2, bottom - h, 310 + h / 2, 798);
    }
}

fn lowercase(p: &mut Outline, ch: char, v: i32, h: i32, size: f32) {
    match ch {
        'a' => {
            let r = 520 - v;
            p.start(90, 267);
            p.curve(145, 210, 220, 180, 314, 180);
            p.curve(452, 180, 520, 246, 520, 378);
            p.line(520, 720);
            p.line(r + 10, 720);
            p.line(r, 652);
            p.curve(316 + v / 3, 704, 263, 730, 199 + v / 3, 730);
            p.curve(120, 730, 54, 670, 54, 570);
            p.curve(54, 462, 135, 407, 295, 407);
            p.line(r, 407);
            p.line(r, 377);
            p.curve(r, 297, 392 - v / 3, 180 + h, 309, 180 + h);
            p.curve(
                241,
                180 + h,
                198,
                271 + h / 3,
                90 + v * 3 / 5,
                267 + h * 3 / 4,
            );
            p.start(r, 407 + h * 5 / 6);
            p.line(294, 407 + h * 5 / 6);
            p.curve(193 + v / 4, 407 + h * 5 / 6, 54 + v, 516, 54 + v, 569);
            p.curve(54 + v, 623, 191 + v / 4, 735 - h, 251, 735 - h);
            p.curve(339 - v / 4, 735 - h, r, 618, r, 563);
        }
        'b' | 'd' | 'p' | 'q' | 'g' => {
            let down = matches!(ch, 'p' | 'q' | 'g');
            let l = 78 + v;
            let b = if ch == 'g' { 686 } else { 730 };
            p.start(78, if down { 190 } else { -24 });
            p.line(if down { l - 10 } else { l }, if down { 190 } else { -24 });
            p.line(l, 257);
            p.curve(213 + v / 2, 207, 268 + v / 3, 180, 354, 180);
            p.curve(481, 180, 553, 278, 553, (b + 180) / 2);
            p.curve(553, b - 98, 481, b, 354, b);
            p.curve(268 + v / 3, b, 213 + v / 2, b - 27, l, b - 77);
            if ch == 'g' {
                p.line(l, 668);
                p.curve(l, 767 - h / 3, 228 + v / 4, 885 - h, 329, 885 - h);
                p.curve(388, 885 - h, 431, 795 - h / 2, 468, 750 - h / 3);
                p.line(529, 804);
                p.curve(480, 857, 414, 885, 324, 885);
                p.curve(162, 885, 78, 808, 78, 661);
            } else {
                p.line(if down { l } else { l - 10 }, if down { 882 } else { 720 });
                p.line(78, if down { 882 } else { 720 });
            }
            p.start(l, 396);
            p.line(l, b - 216);
            p.curve(l, b - 138, 213 + v / 2, b - h, 309, b - h);
            p.curve(412 - v / 3, b - h, 553 - v, b - 145, 553 - v, (b + 180) / 2);
            p.curve(553 - v, 325, 412 - v / 3, 180 + h, 309, 180 + h);
            p.curve(213 + v / 2, 180 + h, l, 318, l, 396);
        }
        'c' => {
            p.start(558, 313);
            p.line(558 - v + 10, 313 + h / 2);
            p.curve(432, 287 + h / 2, 393, 180 + h, 323, 180 + h);
            p.curve(223 + v / 3, 180 + h, 68 + v, 329, 68 + v, 455);
            p.curve(68 + v, 581, 223 + v / 3, 730 - h, 323, 730 - h);
            p.curve(393, 730 - h, 432, 623 - h / 2, 558 - v + 10, 597 - h / 2);
            p.line(558, 597);
            p.curve(517, 686, 436, 730, 322, 730);
            p.curve(161, 730, 68, 626, 68, 455);
            p.curve(68, 284, 161, 180, 322, 180);
            p.curve(436, 180, 517, 224, 558, 313);
        }
        'e' => {
            p.start(65 + v, 484);
            p.curve(65 + v, 592 - h / 4, 230 + v / 3, 730 - h, 335, 730 - h);
            p.curve(401, 730 - h, 449, 627 - h / 2, 484, 578 - h / 4);
            p.line(544, 609);
            p.curve(497, 687, 423, 730, 328, 730);
            p.curve(158, 730, 65, 629, 65, 455);
            p.curve(65, 285, 159, 180, 313, 180);
            p.curve(459, 180, 552, 276, 552, 444);
            p.line(552, 484);
            p.start(65 + v, 484 - h * 5 / 6);
            p.line(552 - v, 484 - h * 5 / 6);
            p.curve(552 - v, 318, 406 - v / 3, 175 + h, 311, 175 + h);
            p.curve(223 + v / 3, 175 + h, 80 + v, 313, 65 + v, 484 - h * 5 / 6);
        }
        'f' => {
            p.start(218, 720);
            p.line(218, 180);
            p.curve(218, 44, 292, -24, 434, -24);
            p.line(539, -24);
            p.line(539, h - 24);
            p.line(438, h - 24);
            p.curve(337 + v / 3, h - 24, 218 + v, 99, 218 + v, 185);
            p.line(218 + v, 720);
            p.rect(74, 203, 517, 203 + h);
        }
        'h' | 'n' | 'u' => {
            let t = if ch == 'h' { -24 } else { 190 };
            let l = 78 + v;
            p.start(78, t);
            p.line(if ch == 'h' { l } else { l - 9 }, t);
            p.line(l, 268);
            p.curve(218 + v / 2, 212, 275 + v / 3, 180, 354, 180);
            p.curve(476, 180, 542, 257, 542, 392);
            p.line(542, 720);
            p.line(542 - v, 720);
            p.line(542 - v, 397);
            p.curve(542 - v, 300 + h / 4, 390 - v / 3, 180 + h, 317, 180 + h);
            p.curve(234 + v / 2, 180 + h, l, 313, l, 397);
            p.line(l, 720);
            p.line(78, 720);
        }
        'i' | 'l' => {
            let r = 298 + v / 2;
            let t = if ch == 'i' { 190 } else { -24 };
            p.rect(129, t, r, t + h);
            p.rect(r - v, t, r, 720);
            p.rect(105, 720 - h, 503, 720);
            if ch == 'i' {
                symbol_dot(p, 36, v + 22);
            }
        }
        'j' => {
            let r = 357 + v / 2;
            p.start(134, 190);
            p.line(r, 190);
            p.line(r, 681);
            p.curve(r, 817, 334, 885, 193, 885);
            p.line(91, 885);
            p.line(91, 885 - h);
            p.line(185, 885 - h);
            p.curve(263, 885 - h, r - v, 764, r - v, 674);
            p.line(r - v, 190 + h);
            p.line(134, 190 + h);
            let d = v / 2 + 11;
            p.rect(357 - d, 36 - d, 357 + d, 36 + d);
        }
        'm' => {
            let l = if (10.0..12.0).contains(&size) { 73 } else { 39 };
            let d = if size < 10.0 { v * 3 / 4 } else { v * 5 / 6 };
            let r = 620 - l;
            p.start(l, 190);
            p.line(l + d - 6, 190);
            p.line(l + d, 249);
            p.curve(l + d + 20, 205, 195, 180, 235, 180);
            p.curve(281, 180, 317, 206, 337, 255);
            p.curve(365, 206, 398, 180, 444, 180);
            p.curve(r - 43, 180, r, 239, r, 351);
            p.line(r, 720);
            for (a, b) in [(310 + d / 2, r - d), (l + d, 310 - d / 2)] {
                let x = (a + b) / 2;
                p.line(b, 720);
                p.line(b, 363);
                p.curve(b, 296, b - 14, 180 + h, x, 180 + h);
                p.curve(a + 23, 180 + h, a, 300, a, 380);
                p.line(a, 720);
            }
            p.line(l, 720);
        }
        'o' => {
            p.bowl(62, 180, 558, 730, 245);
            p.bowl(558 - v, 180 + h, 62 + v, 730 - h, 245 - h);
        }
        'r' => {
            let l = 129 + v;
            p.start(129, 190);
            p.line(l - 10, 190);
            p.line(l, 301);
            p.curve(254 + v / 2, 226, 324, 180, 424, 180);
            p.curve(478, 180, 521, 192, 551, 212);
            p.line(527, 212 + h + 9);
            p.curve(493, 201 + h, 454, 187 + h, 414, 187 + h);
            p.curve(310, 187 + h, l, 352, l, 478);
            p.line(l, 720);
            p.line(129, 720);
        }
        't' => {
            p.rect(54, 190, 514, 190 + h);
            p.start(184, 40);
            p.line(184 + v, 40);
            p.line(184 + v, 533);
            p.curve(184 + v, 613, 304 + v / 3, 720 - h, 398, 720 - h);
            p.line(524, 720 - h);
            p.line(524, 720);
            p.line(386, 720);
            p.curve(250, 720, 184, 659, 184, 540);
        }
        'y' => {
            p.start(39, 190);
            p.line(46 + v, 190);
            p.line(317, 635 - h / 2);
            p.line(575 - v, 190);
            p.line(581, 190);
            p.line(364, 738);
            p.curve(321, 845, 269, 885, 161, 885);
            p.line(89, 885);
            p.line(89, 885 - h);
            p.line(151, 885 - h);
            p.curve(219, 885 - h, 249, 778, 272, 718);
        }
        _ => unreachable!(),
    }
}

fn symbol_dot(p: &mut Outline, center_y: i32, size: i32) {
    let x = 310 - size / 2;
    let y = center_y - size / 2;
    let r = size / 10;
    p.poly(&[
        (x + r, y),
        (x + size - r, y),
        (x + size, y + r),
        (x + size, y + size - r),
        (x + size - r, y + size),
        (x + r, y + size),
        (x, y + size - r),
        (x, y + r),
    ]);
}

fn symbol_comma(p: &mut Outline, size: i32) {
    let left = 310 - size / 2;
    let right = left + size;
    p.start(left, 720 - size);
    p.line(right, 720 - size);
    p.line(right, 680);
    p.curve(right, 755, 310 + size / 8, 817, 310 - size / 3, 848);
    p.line(272 - size / 3, 814);
    p.curve(
        306 - size / 3,
        786,
        310 - size / 7,
        753,
        310 - size / 7,
        720,
    );
    p.line(left, 720);
}

fn symbol_cross(p: &mut Outline, y: i32, w: i32, h: i32, dx: i32, dy: i32) {
    let left = 310 - w;
    let right = 310 + w;
    let top = y - h;
    let bottom = y + h;
    p.poly(&[
        (left, top + dy),
        (left + dx, top),
        (right, bottom - dy),
        (right - dx, bottom),
    ]);
    p.poly(&[
        (left, bottom - dy),
        (right - dx, top),
        (right, top + dy),
        (left + dx, bottom),
    ]);
}

fn symbols(p: &mut Outline, ch: char, v: i32, h: i32) {
    let dot = (v + h) / 2 + 19;
    let side = if matches!(ch, ')' | ']' | '}' | '>') {
        -1
    } else {
        1
    };
    let x = |offset| 310 + side * offset;
    let y = |offset| 405 + side * offset;
    match ch {
        '!' => {
            let top = v / 2 + 9;
            p.poly(&[
                (310 - top, 0),
                (310 + top, 0),
                (310 + v * 3 / 8, 502),
                (310 - v * 3 / 8, 502),
            ]);
            symbol_dot(p, 720 - (dot + 1) / 2, dot);
        }
        '"' | '\'' => {
            let centers: &[i32] = if ch == '"' { &[224, 396] } else { &[310] };
            for &center in centers {
                let half = v * 3 / 8;
                p.poly(&[
                    (center - half, 0),
                    (center + half, 0),
                    (center + half * 3 / 4, 223),
                    (center - half * 3 / 4, 223),
                ]);
            }
        }
        '#' => {
            for offset in [0, 199] {
                let width = v * 3 / 4;
                p.poly(&[
                    (218 + offset, 0),
                    (218 + offset + width, 0),
                    (132 + offset + width, 720),
                    (132 + offset, 720),
                ]);
            }
            p.rect(91, 246 - h / 2, 546, 246 + (h + 1) / 2);
            p.rect(74, 484 - h / 2, 529, 484 + (h + 1) / 2);
        }
        '(' | ')' => {
            p.start(x(29), y(-435));
            p.line(x(29 + v), y(-435));
            p.curve(x(-81 + v), y(-315), x(-148 + v), y(-179), x(-148 + v), y(0));
            p.curve(x(-148 + v), y(179), x(-81 + v), y(315), x(29 + v), y(435));
            p.line(x(29), y(435));
            p.curve(x(-81), y(315), x(-148), y(179), x(-148), y(0));
            p.curve(x(-148), y(-179), x(-81), y(-315), x(29), y(-435));
        }
        '*' => {
            let width = v * 3 / 4;
            p.rect(310 - width / 2, 29, 310 + (width + 1) / 2, 397);
            symbol_cross(p, 213, 170, 124, h * 2 / 5, h * 7 / 10);
        }
        '+' | '±' => {
            let center = if ch == '+' { 395 } else { 290 };
            p.rect(310 - v / 2, center - 192, 310 + (v + 1) / 2, center + 192);
            p.rect(91, center - h / 2, 529, center + (h + 1) / 2);
            if ch == '±' {
                p.rect(91, 720 - h, 529, 720);
            }
        }
        ',' | ';' => {
            if ch == ';' {
                symbol_dot(p, 323 - (dot + 1) / 2, dot);
            }
            symbol_comma(p, dot);
        }
        '-' | '–' | '—' => {
            let half = match ch {
                '-' => 147,
                '–' => 213,
                _ => 293,
            };
            p.rect(310 - half, 395 - h / 2, 310 + half, 395 + (h + 1) / 2);
        }
        '.' | ':' | '·' => {
            if ch == '·' {
                symbol_dot(p, 395, dot);
            } else {
                if ch == ':' {
                    symbol_dot(p, 323 - (dot + 1) / 2, dot);
                }
                symbol_dot(p, 720 - (dot + 1) / 2, dot);
            }
        }
        '/' => p.poly(&[(514 - v, -27), (514, -27), (106 + v, 837), (106, 837)]),
        '<' | '>' => p.poly(&[
            (x(198), 395 - side * 222),
            (x(198), 395 - side * (222 - h)),
            (x(396 * h / 222 - 198), 395),
            (x(198), 395 + side * (222 - h)),
            (x(198), 395 + side * 222),
            (x(-198), 395),
        ]),
        '=' => {
            p.rect(91, 295 - h / 2, 529, 295 + (h + 1) / 2);
            p.rect(91, 495 - h / 2, 529, 495 + (h + 1) / 2);
        }
        '[' | ']' => p.poly(&[
            (x(-103), y(-435)),
            (x(113), y(-435)),
            (x(113), y(-435 + h)),
            (x(-103 + v), y(-435 + h)),
            (x(-103 + v), y(435 - h)),
            (x(113), y(435 - h)),
            (x(113), y(435)),
            (x(-103), y(435)),
        ]),
        '\\' => p.poly(&[(106, -27), (106 + v, -27), (514, 837), (514 - v, 837)]),
        '^' => p.poly(&[
            (310, -9),
            (534, 253),
            (534, 253 + h),
            (310, h - 9),
            (86, 253 + h),
            (86, 253),
        ]),
        '_' => p.rect(64, 879 - h, 556, 879),
        '`' => p.poly(&[(170, -12), (170 + v, -12), (450, 165), (450 - v, 165)]),
        '{' | '}' => {
            let stem = -96 + v;
            let shoulder = (70 + stem) / 2;
            p.start(x(122), y(-435));
            p.line(x(122), y(-435 + h));
            p.line(x(70), y(-435 + h));
            p.curve(x(shoulder), y(-435 + h), x(stem), y(-302), x(stem), y(-263));
            p.line(x(stem), y(-139));
            p.curve(x(stem), y(-64), x(stem - 24), y(-22), x(stem - 75), y(0));
            p.curve(x(stem - 24), y(22), x(stem), y(64), x(stem), y(139));
            p.line(x(stem), y(263));
            p.curve(x(stem), y(302), x(shoulder), y(435 - h), x(70), y(435 - h));
            p.line(x(122), y(435 - h));
            p.line(x(122), y(435));
            p.line(x(70), y(435));
            p.curve(x(-32), y(435), x(-96), y(368), x(-96), y(263));
            p.line(x(-96), y(139));
            p.curve(x(-96), y(70), x(-127), y(h / 2), x(-180), y(h / 2));
            p.line(x(-196), y(h / 2));
            p.line(x(-196), y(-h / 2));
            p.line(x(-180), y(-h / 2));
            p.curve(x(-127), y(-h / 2), x(-96), y(-70), x(-96), y(-139));
            p.line(x(-96), y(-263));
            p.curve(x(-96), y(-368), x(-32), y(-435), x(70), y(-435));
        }
        '|' => p.rect(310 - v / 2, -38, 310 + (v + 1) / 2, 885),
        '~' => {
            let top = h / 2;
            let bottom = (h + 1) / 2;
            p.start(68, 402 - top);
            p.curve(129, 324 - top, 194, 319 - top, 263, 370 - top);
            p.curve(342, 427 - top, 417, 478 - top, 552, 374 - top);
            p.line(552, 374 + bottom);
            p.curve(417, 478 + bottom, 342, 427 + bottom, 263, 370 + bottom);
            p.curve(194, 319 + bottom, 129, 324 + bottom, 68, 402 + bottom);
        }
        '×' => {
            let diagonal = (v + h) * 7 / 20;
            symbol_cross(p, 395, 206, 206, diagonal, diagonal);
        }
        '°' => {
            let ring = (v + h) * 3 / 10 + 7;
            let horizontal = ring * 9 / 10;
            p.oval(152, -12, 468, 282);
            p.hole(152 + ring, -12 + horizontal, 468 - ring, 282 - horizontal);
        }
        _ => {
            p.rect(81, 0, 539, h);
            p.rect(81, 720 - h, 539, 720);
            p.rect(81, h, 81 + v, 720 - h);
            p.rect(539 - v, h, 539, 720 - h);
        }
    }
}
fn build_glyph(p: &mut Outline, ch: char, v: i32, h: i32, size: f32) {
    p.edges.clear();
    // Reduce contrast in crowded forms at text sizes to preserve white space.
    let h = if size <= 14.0 && matches!(ch, 'a' | 'e' | 'g' | 's' | '&') {
        h * 9 / 10
    } else {
        h
    };
    match ch {
        '0'..='9' => digits(p, ch, v, h, size),
        'S' | 's' | '$' => s_shape(p, ch, v, h),
        'A'..='Z' | 'k' | 'v' | 'w' | 'x' | 'z' => capitals(p, ch, v, h),
        'a'..='z' => lowercase(p, ch, v, h, size),
        '?' => {
            p.start(74, 149);
            p.curve(105, 48, 195, -10, 318, -10);
            p.curve(455, -10, 540, 62, 540, 179);
            p.curve(540, 271, 487, 317, 416, 368);
            p.curve(361, 409, 310 + v / 2, 437, 310 + v / 2, 502);
            p.line(310 - v / 2, 502);
            p.curve(310 - v / 2, 401, 278, 363, 350, 307);
            p.curve(418 - v / 3, 260, 540 - v, 235, 540 - v, 181);
            p.curve(540 - v, 114, 404 - v / 3, h - 10, 315, h - 10);
            p.curve(233, h - 10, 186 + v / 3, h + 34, 74 + v, 149 + h / 3);
            symbol_dot(p, 710 - v / 2, v + 20);
        }
        '%' => {
            let d = v * 3 / 5;
            p.poly(&[(535 - d, 0), (535, 0), (85 + d, 720), (85, 720)]);
            for (x, y) in [(31, -7), (333, 409)] {
                p.bowl(x, y, x + 256, y + 318, 129);
                p.bowl(x + 256 - d, y + d, x + d, y + 318 - d, 129 - d);
            }
        }
        '&' => {
            let d = v * 3 / 4;
            p.start(271, -10);
            p.curve(382, -10, 454, 51, 454, 148);
            p.curve(454, 238, 394, 288, 301, 346);
            p.line(423, 490);
            p.curve(456, 464, 469, 415, 472, 366);
            p.line(472 + d, 366);
            p.curve(465 + d, 440, 446 + d, 503, 435 + d * 2 / 3, 565);
            p.line(610, 720);
            p.line(601 - v, 720);
            p.line(432 - v / 4, 641);
            p.curve(358, 704, 301, 730, 246, 730);
            p.curve(117, 730, 32, 656, 32, 539);
            p.curve(32, 450, 78, 392, 174, 327);
            p.curve(116, 253, 94, 208, 94, 152);
            p.curve(94, 57, 165, -10, 271, -10);
            p.start(246, 284);
            p.curve(325, 231, 454 - d, 207, 454 - d, 149);
            p.curve(454 - d, 94, 327, h - 14, 270, h - 14);
            p.curve(210, h - 14, 94 + d, 96, 94 + d, 153);
            p.curve(94 + d, 194, 203, 231, 246, 284);
            p.start(220, 385);
            p.curve(160, 427, 32 + v, 469, 32 + v, 533);
            p.curve(32 + v, 607, 188, 730 - h, 258, 730 - h);
            p.curve(304, 730 - h, 337, 612, 394 - v / 4, 577);
        }
        '@' => {
            let d = v * 7 / 12;
            p.start(461, 731);
            p.curve(420, 755, 372, 768, 306, 768);
            p.curve(111, 768, 24, 654, 24, 390);
            p.curve(24, 128, 121, -10, 324, -10);
            p.curve(502, -10, 596, 104, 596, 331);
            p.line(596, 457);
            p.curve(596, 557, 552, 608, 480, 608);
            p.curve(433, 608, 399, 584, 383, 546);
            p.curve(364, 584, 334, 606, 285, 606);
            p.curve(204, 606, 154, 536, 154, 410);
            p.curve(154, 283, 206, 211, 284, 211);
            p.curve(329, 211, 361, 231, 379, 264);
            p.line(385, 221);
            p.line(379 + d, 221);
            p.line(379 + d, 463);
            p.curve(379 + d, 524, 460, 608 - d, 483, 608 - d);
            p.curve(518, 608 - d, 596 - d, 513, 596 - d, 454);
            p.line(596 - d, 335);
            p.curve(596 - d, 144, 465 - d / 2, d - 10, 323, d - 10);
            p.curve(159 + d / 2, d - 10, 24 + d, 165, 24 + d, 390);
            p.curve(24 + d, 622, 165 + d / 2, 768 - d, 310, 768 - d);
            p.curve(367, 768 - d, 407, 699 - d, 441, 676 - d / 2);
            p.hole(154 + d, 211 + d, 379, 606 - d);
        }
        _ => symbols(p, ch, v, h),
    }
    p.close();
}

#[inline(always)]
fn sanitize_size_px(size_px: f32) -> f32 {
    if size_px.is_finite() {
        size_px.clamp(1.0, 2048.0)
    } else {
        1.0
    }
}

#[inline(always)]
fn advance_px(size_px: f32) -> f32 {
    (sanitize_size_px(size_px) * ADVANCE_RATIO).max(1.0)
}

/// Horizontal pixel width of `text` rendered at `size_px`.
pub fn text_width_px(text: &str, size_px: f32, _weight: FontWeight) -> usize {
    let count = text.chars().count();
    if count == 0 {
        return 0;
    }
    (count as f32 * advance_px(size_px)).ceil().max(0.0) as usize
}

/// Tight cap/line pixel height of `text` rendered at `size_px`.
pub fn text_height_px(size_px: f32, _weight: FontWeight) -> usize {
    (sanitize_size_px(size_px) * 0.92).ceil().max(1.0) as usize
}

const SAMPLES: usize = 8;

// Sample horizontal scanlines and integrate the exact horizontal span
// inside each pixel. Nonzero winding unites overlapping stems before blending.
fn raster_row(
    edges: &[[f32; 4]],
    y: usize,
    samples: &mut [Vec<(f32, i32)>; SAMPLES],
    coverage: &mut [f32],
) {
    coverage.fill(0.0);
    let y = y as f32;
    for &[x0, y0, x1, y1] in edges {
        if y0.max(y1) <= y || y0.min(y1) >= y + 1.0 || y0 == y1 {
            continue;
        }
        let slope = (x1 - x0) / (y1 - y0);
        let direction = if y0 < y1 { 1 } else { -1 };
        for (i, crossings) in samples.iter_mut().enumerate() {
            let sy = y + (i as f32 + 0.5) / SAMPLES as f32;
            // A shared vertex counts only at the upper end of an edge.
            if (y0 <= sy) != (y1 <= sy) {
                crossings.push((x0 + (sy - y0) * slope, direction));
            }
        }
    }
    for crossings in samples {
        crossings.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        let mut winding = 0;
        let mut left = 0.0;
        for (right, dir) in crossings.drain(..) {
            if winding == 0 {
                left = right;
            }
            winding += dir;
            if winding == 0 {
                let end = (right.ceil() as usize).min(coverage.len());
                for (i, cov) in coverage[..end].iter_mut().enumerate().skip(left as usize) {
                    let x = i as f32;
                    *cov += right.min(x + 1.0) - left.max(x);
                }
            }
        }
        debug_assert_eq!(winding, 0);
    }
}

#[inline(always)]
fn blend_pixel(dst: &mut [u8], color: [u8; 3], alpha: u8) {
    if alpha == 0 {
        return;
    }
    if alpha == 255 {
        dst[0] = color[0];
        dst[1] = color[1];
        dst[2] = color[2];
        return;
    }
    let a = alpha as u16;
    let inv = 255 - a;
    dst[0] = ((color[0] as u16 * a + dst[0] as u16 * inv + 127) / 255) as u8;
    dst[1] = ((color[1] as u16 * a + dst[1] as u16 * inv + 127) / 255) as u8;
    dst[2] = ((color[2] as u16 * a + dst[2] as u16 * inv + 127) / 255) as u8;
}

/// Draw crisp anti-aliased text into an RGB band buffer spanning global rows
/// `[band_y0, band_y0 + band_h)`, clipped strictly to horizontal pixels `[clip_x0, clip_x1)`.
#[allow(clippy::too_many_arguments)]
pub fn draw_text_in_band(
    band_rgb: &mut [u8],
    img_w: usize,
    band_y0: usize,
    band_h: usize,
    text: &str,
    x0: usize,
    y0: usize,
    clip_x0: usize,
    clip_x1: usize,
    size_px: f32,
    weight: FontWeight,
    color: [u8; 3],
) {
    let s = sanitize_size_px(size_px);
    let line_h = text_height_px(s, weight);
    let start_y = band_y0.saturating_sub(y0);
    let end_y = (band_y0 + band_h).saturating_sub(y0).min(line_h);
    let end_x = clip_x1.min(img_w);
    if start_y >= end_y || clip_x0 >= end_x {
        return;
    }

    // Fit common stem edges and vertical zones to the pixel grid, while
    // retaining fractional advances so rounding never accumulates along a ruler.
    let adv = advance_px(s);
    let hinted = s <= 18.0;
    let snap = |x: f32| if hinted { x.round() } else { x };
    let width = snap(s * 0.474).min(adv.floor() - 1.0).max(1.0);
    let sx = width / 474.0;
    let top = snap(s * 0.06);
    let cap = snap(s * 0.72).max(1.0);
    let x_height = snap(cap * 530.0 / 720.0);
    let descent = (line_h as f32 - top - cap).min(s * 0.165);
    // Vertical and horizontal stroke widths in design units.
    let (v, h) = match weight {
        FontWeight::Regular => (
            (1.0 / sx).round().clamp(88.0, 110.0) as i32,
            (720.0 / cap).round().clamp(78.0, 106.0) as i32,
        ),
        FontWeight::Bold if s < 14.0 => (132, 115),
        FontWeight::Bold => (138, 120),
    };

    let mut outline = Outline::default();
    let mut samples = std::array::from_fn(|_| Vec::new());
    let mut coverage = Vec::new();
    for (i, ch) in text.chars().enumerate() {
        let pen = x0 as f32 + i as f32 * adv;
        let origin = snap(pen + (adv - width) * 0.5) - 73.0 * sx;
        let left = (origin.floor() as usize).max(clip_x0);
        let right = ((origin + 620.0 * sx).ceil() as usize).min(end_x);
        if left >= end_x {
            break;
        }
        if left >= right || ch == ' ' {
            continue;
        }
        build_glyph(&mut outline, ch, v, h, s);
        let map_x = |x: f32| {
            let x = match ch {
                '9' | 'd' | 'q' | 'g' | 'u' => 620.0 - x,
                's' => 310.0 + (x - 310.0) * 0.90,
                _ => x,
            };
            origin - left as f32 + x * sx
        };
        let map_y = |y: f32| {
            if hinted && matches!(ch, '-' | '–' | '—') {
                let thickness = (h as f32 * cap / 720.0).max(1.0);
                let start = (395.0 * cap / 720.0 - thickness / 2.0).round();
                return top + start + if y > 395.0 { thickness } else { 0.0 };
            }
            let y = match ch {
                '9' => 720.0 - y,
                'u' => 910.0 - y,
                _ => y,
            };
            top + if y < 190.0 {
                y * (cap - x_height) / 190.0
            } else if y <= 720.0 {
                cap + (y - 720.0) * x_height / 530.0
            } else {
                cap + (y - 720.0) * descent / 165.0
            }
        };
        for edge in &mut outline.edges {
            let [x1, y1, x2, y2] = *edge;
            *edge = [map_x(x1), map_y(y1), map_x(x2), map_y(y2)];
        }
        coverage.resize(right - left, 0.0);
        for y in start_y..end_y {
            raster_row(&outline.edges, y, &mut samples, &mut coverage);
            let row = ((y0 + y - band_y0) * img_w + left) * 3;
            for (px, &cov) in coverage.iter().enumerate() {
                let alpha = (cov * (255.0 / SAMPLES as f32) + 0.5) as u8;
                if alpha > 0 {
                    let ix = row + px * 3;
                    blend_pixel(&mut band_rgb[ix..ix + 3], color, alpha);
                }
            }
        }
    }
}

/// Measure badge dimensions `(width, height)` including padding around `text`.
pub fn badge_size_px(
    text: &str,
    size_px: f32,
    weight: FontWeight,
    pad_x: usize,
    pad_y: usize,
) -> (usize, usize) {
    let tw = text_width_px(text, size_px, weight);
    let th = text_height_px(size_px, weight);
    (
        tw.saturating_add(pad_x.saturating_mul(2)),
        th.saturating_add(pad_y.saturating_mul(2)),
    )
}

/// Draw a subtle CAD pill/badge (translucent background + hairline border + anti-aliased text)
/// clipped to `[clip_x0, clip_x1)` within the current raster band.
#[allow(clippy::too_many_arguments)]
pub fn draw_badge_in_band(
    band_rgb: &mut [u8],
    img_w: usize,
    band_y0: usize,
    band_h: usize,
    text: &str,
    x0: usize,
    y0: usize,
    clip_x0: usize,
    clip_x1: usize,
    size_px: f32,
    weight: FontWeight,
    pad_x: usize,
    pad_y: usize,
    text_color: [u8; 3],
    bg_color: [u8; 3],
    bg_alpha: u8,
    border_color: [u8; 3],
) {
    let (bw, bh) = badge_size_px(text, size_px, weight, pad_x, pad_y);
    let band_y1 = band_y0.saturating_add(band_h);
    let rx0 = x0;
    let ry0 = y0;
    let rx1 = x0.saturating_add(bw);
    let ry1 = y0.saturating_add(bh);
    if ry0 >= band_y1 || ry1 <= band_y0 || clip_x0 >= clip_x1 {
        return;
    }

    let y_start = ry0.max(band_y0);
    let y_end = ry1.min(band_y1);
    let x_start = rx0.max(clip_x0);
    let x_end = rx1.min(clip_x1.min(img_w));

    for py in y_start..y_end {
        let ly = py - band_y0;
        let row_off = ly * img_w;
        let is_top = py == ry0;
        let is_bot = py + 1 == ry1;
        for px in x_start..x_end {
            let is_left = px == rx0;
            let is_right = px + 1 == rx1;
            // Trim 1px outer corners for a refined CAD tag feel.
            if (is_top || is_bot) && (is_left || is_right) {
                continue;
            }
            let idx = (row_off + px) * 3;
            if is_top || is_bot || is_left || is_right {
                blend_pixel(&mut band_rgb[idx..idx + 3], border_color, 210);
            } else {
                blend_pixel(&mut band_rgb[idx..idx + 3], bg_color, bg_alpha);
            }
        }
    }

    draw_text_in_band(
        band_rgb,
        img_w,
        band_y0,
        band_h,
        text,
        x0 + pad_x,
        y0 + pad_y,
        clip_x0,
        clip_x1,
        size_px,
        weight,
        text_color,
    );
}
