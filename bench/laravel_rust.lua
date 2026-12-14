-- Repeat the upstream 50/20/10/20 latest/next/previous/detail mix.
local requests, index = {}, 0
local feed = "/api/v1/chirps"
function init()
    local latest = wrk.format("GET", feed)
    local older = wrk.format("GET", feed .. "?page=2")
    local previous = wrk.format("GET", feed .. "?page=1")
    for i = 0, 499 do
        local pool = i % 5 < 4 and 20 or 100
        local detail = wrk.format("GET", feed .. "/" .. (200 - math.floor(i / 5) % pool))
        local third = i % 2 == 0 and previous or latest
        for _, r in ipairs({latest, older, latest, third, detail}) do
            requests[#requests + 1] = r
        end
    end
end

function request()
    index = index % #requests + 1
    return requests[index]
end

function done(summary, latency)
    local e = summary.errors
    local errors = e.connect + e.read + e.write + e.status + e.timeout
    io.write(string.format('{"requests":%d,"errors":%d,"req_s":%.3f,"p50_us":%d,"p95_us":%d,"p99_us":%d}\n',
        summary.requests, errors, 1e6 * summary.requests / summary.duration,
        latency:percentile(50), latency:percentile(95), latency:percentile(99)))
end
