(define (problem sokoban-ref-scenario3-model-b)
  (:domain sokoban-model-b)

  (:objects
    c1_1 c1_2 c1_3 c1_4 c1_5
    c2_1 c2_2 c2_3 c2_4 c2_5
    c3_1 c3_2 c3_3      c3_5
    c4_1 c4_2 c4_3 c4_4 c4_5
    c5_1 c5_2 c5_3 c5_4      - cell

    b1 b2 - box
  )

  (:init
    ;; Robot in c3_2 rivolto verso Est (slide 14)
    (robot-at c3_2)
    (facing e)

    ;; Tabella delle rotazioni
    (turn-left n w) (turn-left w s) (turn-left s e) (turn-left e n)
    (turn-right n e) (turn-right e s) (turn-right s w) (turn-right w n)

    (box-at b1 c2_2) (has-box c2_2)
    (box-at b2 c4_2) (has-box c4_2)

    (clear c1_1) (clear c1_2) (clear c1_3) (clear c1_4) (clear c1_5)
    (clear c2_1)              (clear c2_3) (clear c2_4) (clear c2_5)
    (clear c3_1) (clear c3_2) (clear c3_3)              (clear c3_5)
    (clear c4_1)              (clear c4_3) (clear c4_4) (clear c4_5)
    (clear c5_1) (clear c5_2) (clear c5_3) (clear c5_4)

    (not-sink c1_1) (not-sink c1_2) (not-sink c1_3) (not-sink c1_4) (not-sink c1_5)
    (not-sink c2_1) (not-sink c2_2) (not-sink c2_3) (not-sink c2_4) (not-sink c2_5)
    (not-sink c3_1) (not-sink c3_2) (not-sink c3_3)                 (not-sink c3_5)
    (not-sink c4_1) (not-sink c4_2) (not-sink c4_3) (not-sink c4_4) (not-sink c4_5)
    (not-sink c5_1) (not-sink c5_2) (not-sink c5_3) (not-sink c5_4)

    ;; Adiacenze Est/Ovest
    (adj c1_1 c1_2 e) (adj c1_2 c1_1 w) (adj c1_2 c1_3 e) (adj c1_3 c1_2 w)
    (adj c1_3 c1_4 e) (adj c1_4 c1_3 w) (adj c1_4 c1_5 e) (adj c1_5 c1_4 w)
    (adj c2_1 c2_2 e) (adj c2_2 c2_1 w) (adj c2_2 c2_3 e) (adj c2_3 c2_2 w)
    (adj c2_3 c2_4 e) (adj c2_4 c2_3 w) (adj c2_4 c2_5 e) (adj c2_5 c2_4 w)
    (adj c3_1 c3_2 e) (adj c3_2 c3_1 w) (adj c3_2 c3_3 e) (adj c3_3 c3_2 w)
    (adj c4_1 c4_2 e) (adj c4_2 c4_1 w) (adj c4_2 c4_3 e) (adj c4_3 c4_2 w)
    (adj c4_3 c4_4 e) (adj c4_4 c4_3 w) (adj c4_4 c4_5 e) (adj c4_5 c4_4 w)
    (adj c5_1 c5_2 e) (adj c5_2 c5_1 w) (adj c5_2 c5_3 e) (adj c5_3 c5_2 w)
    (adj c5_3 c5_4 e) (adj c5_4 c5_3 w)

    ;; Adiacenze Nord/Sud
    (adj c1_1 c2_1 s) (adj c2_1 c1_1 n) (adj c2_1 c3_1 s) (adj c3_1 c2_1 n)
    (adj c3_1 c4_1 s) (adj c4_1 c3_1 n) (adj c4_1 c5_1 s) (adj c5_1 c4_1 n)
    (adj c1_2 c2_2 s) (adj c2_2 c1_2 n) (adj c2_2 c3_2 s) (adj c3_2 c2_2 n)
    (adj c3_2 c4_2 s) (adj c4_2 c3_2 n) (adj c4_2 c5_2 s) (adj c5_2 c4_2 n)
    (adj c1_3 c2_3 s) (adj c2_3 c1_3 n) (adj c2_3 c3_3 s) (adj c3_3 c2_3 n)
    (adj c3_3 c4_3 s) (adj c4_3 c3_3 n) (adj c4_3 c5_3 s) (adj c5_3 c4_3 n)
    (adj c1_4 c2_4 s) (adj c2_4 c1_4 n)
    (adj c4_4 c5_4 s) (adj c5_4 c4_4 n)
    (adj c1_5 c2_5 s) (adj c2_5 c1_5 n) (adj c2_5 c3_5 s) (adj c3_5 c2_5 n)
    (adj c3_5 c4_5 s) (adj c4_5 c3_5 n)
  )

  (:goal (and
    (has-box c1_4)
    (has-box c4_4)
  ))
)
