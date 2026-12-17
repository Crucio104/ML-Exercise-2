(define (domain sokoban-model-a)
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

    ;; Scenario 2: una cella target "sink" rimuove la cassa quando viene raggiunta
    (sink ?c - cell)
    (not-sink ?c - cell)

    ;; Stato dinamico
    (robot-at ?c - cell)
    (box-at ?b - box ?c - cell)
    (has-box ?c - cell)
    (clear ?c - cell)
    (box-delivered ?b - box)
  )

  ;; Spostamento a vuoto del robot in una cella adiacente libera
  (:action move
    :parameters (?from ?to - cell ?d - direction)
    :precondition (and
      (robot-at ?from)
      (adj ?from ?to ?d)
      (clear ?to)
    )
    :effect (and
      (not (robot-at ?from))
      (robot-at ?to)
    )
  )

  ;; Spinta di una cassa in una cella normale (non-sink): Scenari 1, 2 (passi intermedi) e 3
  (:action push
    :parameters (?from ?box_cell ?after_cell - cell ?b - box ?d - direction)
    :precondition (and
      (robot-at ?from)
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

  ;; Spinta di una cassa dentro il target sink (Scenario 2): la cassa viene rimossa
  (:action push-to-sink
    :parameters (?from ?box_cell ?after_cell - cell ?b - box ?d - direction)
    :precondition (and
      (robot-at ?from)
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
)
