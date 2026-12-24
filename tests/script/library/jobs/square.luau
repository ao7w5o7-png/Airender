--!strict

return function(number: number): number
    assert(number >= 0, "less than nothing")
    return number * number
end
