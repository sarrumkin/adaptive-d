"""Original function specifications and exact examples, frozen before inference."""

# Each case is (positional arguments, expected JSON-compatible return value).
TASKS = {
    "sequence": [
        ("open_run_sizes(values)", "Return the lengths of maximal adjacent runs of equal values.",
         [([[]], []), ([[1]], [1]), ([[2,2,1,2]], [2,1,1]), ([["x","x","y","y"]],[2,2]), ([[0,0,0]],[3])]),
        ("open_strict_peaks(values)", "Return indices of interior values strictly greater than both immediate neighbours.",
         [([[]],[]), ([[2]],[]), ([[1,3,2,4,0]],[1,3]), ([[1,2,2,1]],[]), ([[-3,-1,-2]],[1])]),
        ("open_drop_neighbors(values)", "Return a new list with every adjacent run replaced by its first item.",
         [([[]],[]), ([[0]],[0]), ([[0,0,2,0]],[0,2,0]), ([["a","a","b"]],["a","b"]), ([[1,2,1]],[1,2,1])])],
    "strings": [
        ("open_word_lengths(text)", "Split on whitespace and return the lengths of the resulting words.",
         [([""],[]),(["  "],[]),(["a long trip"],[1,4,4]),(["one\ttwo\nthree"],[3,3,5]),(["x"],[1])]),
        ("open_swap_ends(text)", "Swap the first and last characters; strings shorter than two stay unchanged.",
         [([""],""),(["x"],"x"),(["ab"],"ba"),(["desk"],"kesd"),(["aba"],"aba")]),
        ("open_upper_positions(text)", "Return the zero-based indices of uppercase letters.",
         [([""],[]),(["aBzQ"],[1,3]),(["29!"],[]),(["TREE"],[0,1,2,3]),(["aЯб"],[1])])],
    "mapping": [
        ("open_group_initial(words)", "Group nonempty strings by their first character in a dictionary of lists. Keep input order.",
         [([[]],{}),([[""]],{}),([["a","at","be"]],{"a":["a","at"],"b":["be"]}),([["B","b"]],{"B":["B"],"b":["b"]}),([["","x","x"]],{"x":["x","x"]})]),
        ("open_last_positions(items)", "Return a dictionary mapping each input string to the zero-based index of its last occurrence.",
         [([[]],{}),([["a"]],{"a":0}),([["a","b","a"]],{"a":2,"b":1}),([["",""]],{"":1}),([["x","y","z"]],{"x":0,"y":1,"z":2})]),
        ("open_key_totals(pairs)", "Each pair contains a string key and an integer. Return the sum for each key, retaining zero totals.",
         [([[]],{}),([[["x",3]]],{"x":3}),([[["a",2],["b",4],["a",-2]]],{"a":0,"b":4}),([[["",0]]],{"":0}),([[["t",-2],["t",-1]]],{"t":-3})])],
    "numbers": [
        ("open_prefix_products(values)", "Return cumulative products from left to right, including each current element.",
         [([[]],[]),([[3]],[3]),([[2,3,4]],[2,6,24]),([[4,0,9]],[4,0,0]),([[-2,-3,2]],[-2,6,12])]),
        ("open_step_deltas(values)", "Return each value minus its immediate predecessor, starting at index one.",
         [([[]],[]),([[2]],[]),([[4,1,2]],[-3,1]),([[2,2,2]],[0,0]),([[-3,4]],[7])]),
        ("open_even_index_sum(values)", "Return the sum of the elements at zero-based even indices.",
         [([[]],0),([[3]],3),([[2,4,7,9]],9),([[-2,3,-7]],-9),([[0,99]],0)])],
    "lists": [
        ("open_chunks(values, width)", "Width is a positive integer. Return consecutive sublists of at most width elements.",
         [([[],3],[]),([[2],5],[[2]]),([[1,2,3,4,5],2],[[1,2],[3,4],[5]]),([[0,1],1],[[0],[1]]),([[1,2,3],3],[[1,2,3]])]),
        ("open_rotate_left(values, steps)", "Rotate a list left by steps (possibly negative) and return a list. An empty input returns an empty list.",
         [([[],4],[]),([[1,2,3],1],[2,3,1]),([[1,2,3],-1],[3,1,2]),([[1,2],4],[1,2]),([["a"],17],["a"])]),
        ("open_interleave(left, right)", "Alternate elements starting with left; append the remainder of either list.",
         [([[],[]],[]),([[1,2],[]],[1,2]),([[],[3]],[3]),([[1,2,3],[8]],[1,8,2,3]),([["a"],["b","c"]],["a","b","c"])])],
    "ordering": [
        ("open_length_sort(words)", "Return a copy sorted by length; preserve input order among equally long strings.",
         [([[]],[]),([["a"]],["a"]),([["bb","a","cc",""]],["","a","bb","cc"]),([["z","a"]],["z","a"]),([["foo","xy","b"]],["b","xy","foo"])]),
        ("open_unique_last(values)", "Keep only the last occurrence of each integer, in the order of the retained positions.",
         [([[]],[]),([[1]],[1]),([[2,1,2,3,1]],[2,3,1]),([[0,0]],[0]),([[1,2,3]],[1,2,3])]),
        ("open_sorted_gaps(values)", "Sort the distinct integers, then return differences between consecutive sorted distinct values.",
         [([[]],[]),([[3,3]],[]),([[4,1,9,4]],[3,5]),([[-2,0,-8]],[6,2]),([[0,1]],[1])])],
    "grids": [
        ("open_column_totals(rows)", "Return column sums for a rectangular list of equal-length integer rows. The empty matrix returns an empty list.",
         [([[]],[]),([[[],[]]],[]),([[[1,2],[3,7]]],[4,9]),([[[4],[0],[-1]]],[3]),([[[-1,0,6]]],[-1,0,6])]),
        ("open_longest_row(rows)", "Return the index of the longest row, choosing the first on ties. Return -1 for no rows.",
         [([[]],-1),([[[]]],0),([[[1],[2,3],[]]],1),([[[1,2],[3,4]]],0),([[[],[0]]],1)]),
        ("open_nonzero_cells(rows)", "For ragged integer rows, return [row, column] pairs for nonzero cells, in row-major order.",
         [([[]],[]),([[[],[]]],[]),([[[0,4],[-1]]],[[0,1],[1,0]]),([[[0,0]]],[]),([[[],[3,0,8]]],[[1,0],[1,2]])])]
}
