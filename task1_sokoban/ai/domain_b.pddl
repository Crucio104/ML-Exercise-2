(define (domain sokoban-model-b)
  (:requirements :strips :typing)

  (:types
    cell
    box
    direction
  )

  (:constants
    n s e w - direction
  )

  (:predicates
    ;; Relazione statica di adiacenza sulla griglia (i muri non hanno archi)
    (adj ?c1 ?c2 - cell ?d - direction)

    ;; Relazioni statiche di rotazione sul posto (90 gradi)
    (turn-left ?d1 ?d2 - direction)
    (turn-right ?d1 ?d2 - direction)

    ;; Scenario 2: una cella target "sink" rimuove la cassa quando viene raggiunta
    (sink ?c - cell)
    (not-sink ?c - cell)

    ;; Stato dinamico
    (robot-at ?c - cell)
    (facing ?d - direction)
    (box-at ?b - box ?c - cell)
    (has-box ?c - cell)
    (clear ?c - cell)
    (box-delivered ?b - box)
  )

  ;; Azione 'f' (avanti di 1 cella a vuoto)
  (:action f-move
    :parameters (?from ?to - cell ?d - direction)
    :precondition (and
      (robot-at ?from)
      (facing ?d)
      (adj ?from ?to ?d)
      (clear ?to)
    )
    :effect (and
      (not (robot-at ?from))
      (robot-at ?to)
    )
  )

  ;; Azione 'f' (avanti di 1 cella spingendo una cassa in una cella non-sink)
  (:action f-push
    :parameters (?from ?box_cell ?after_cell - cell ?b - box ?d - direction)
    :precondition (and
      (robot-at ?from)
      (facing ?d)
      (box-at ?b ?box_cell)
      (adj ?from ?box_cell ?d)
      (adj ?box_cell ?after_cell ?d)
      (clear ?after_cell)
      (not-sink ?after_cell)
    )
    :effect (and
      (not (robot-at ?from))
      (robot-at ?box_cell)
      (not (box-at ?b ?box_cell))
      (box-at ?b ?after_cell)
      (not (has-box ?box_cell))
      (has-box ?after_cell)
      (clear ?box_cell)
      (not (clear ?after_cell))
    )
  )

  ;; Azione 'f' (avanti di 1 cella spingendo una cassa nel target sink - Scenario 2)
  (:action f-push-to-sink
    :parameters (?from ?box_cell ?after_cell - cell ?b - box ?d - direction)
    :precondition (and
      (robot-at ?from)
      (facing ?d)
      (box-at ?b ?box_cell)
      (adj ?from ?box_cell ?d)
      (adj ?box_cell ?after_cell ?d)
      (clear ?after_cell)
      (sink ?after_cell)
    )
    :effect (and
      (not (robot-at ?from))
      (robot-at ?box_cell)
      (not (box-at ?b ?box_cell))
      (not (has-box ?box_cell))
      (clear ?box_cell)
      (box-delivered ?b)
    )
  )

  ;; Rotazione di 90 gradi a sinistra sul posto
  (:action turn_left_90
    :parameters (?d1 ?d2 - direction)
    :precondition (and
      (facing ?d1)
      (turn-left ?d1 ?d2)
    )
    :effect (and
      (not (facing ?d1))
      (facing ?d2)
    )
  )

  ;; Rotazione di 90 gradi a destra sul posto
  (:action turn_right_90
    :parameters (?d1 ?d2 - direction)
    :precondition (and
      (facing ?d1)
      (turn-right ?d1 ?d2)
    )
    :effect (and
      (not (facing ?d1))
      (facing ?d2)
    )
  )
)
