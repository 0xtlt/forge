local function fib(n)
  if n < 2 then return n end
  return fib(n - 1) + fib(n - 2)
end
local function counter()
  local total = 0
  return function(n)
    total = (total * 31 + n) & 0x7fffffff
    return total
  end
end
local add, items = counter(), {}
for i = 1, 20000 do items[i] = add(i) end
table.sort(items)
local stream = coroutine.wrap(function()
  for i = 1, #items, 7 do coroutine.yield(items[i]) end
end)
for value in stream do add(value) end
local sum = 0
for word, value in ("a=12 b=2 c=91 "):rep(5000):gmatch("(%a+)=(%d+)") do
  sum = sum + word:byte() * tonumber(value)
end
local success, message = pcall(function() error("caught", 0) end)
assert(not success and message == "caught")
print(fib(30), #items, items[9999], add(sum), sum, message)
