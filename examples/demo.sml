fun id x = x

fun fact n =
  if n = 0 then 1 else n * fact (n - 1)

datatype 'a option = NONE | SOME of 'a

fun map f nil = nil
  | map f (h :: t) = f h :: map f t

val nums = map (fn x => x + 1) [1, 2, 3]
val answer = fact 6
val tagged = SOME (id answer)
