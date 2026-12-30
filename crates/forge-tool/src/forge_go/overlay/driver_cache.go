package cache

import (
	"bytes"
	"cmd/go/internal/cacheprog"
	"crypto/sha256"
	"strings"
	"unicode/utf8"
)

// Requests between Forge's driver and Forge's own cache helper. The helper
// announces the command below only to this driver, and only then does any of
// this apply.
const forgePutFile = cacheprog.Cmd("forge-put-file")

// ForgePutFile stores the finished file under a without sending it through
// the pipe: the helper clones it before it computes the output ID.
func (c *ProgCache) ForgePutFile(a ActionID, file string) bool {
	if !c.can[forgePutFile] || len(file) == 0 || len(file) > 1024 || !utf8.ValidString(file) {
		return false
	}
	res, err := c.send(c.ctx, &cacheprog.Request{
		Command:  forgePutFile,
		ActionID: a[:],
		Body:     strings.NewReader(file),
		BodySize: int64(len(file)),
	})
	var out OutputID
	if err != nil || res.DiskPath == "" || copy(out[:], res.OutputID) != len(res.OutputID) {
		return false
	}
	c.noteOutputFile(out, res.DiskPath)
	return true
}

// forgePutBytes writes a small entry without waiting for its answer. The
// helper's reader handles the requests in their order, so a later get finds
// the entry. Callers of PutBytes use neither its ID nor its file. Close
// waits for the answers.
func (c *ProgCache) forgePutBytes(a ActionID, data []byte) bool {
	if !c.can[forgePutFile] || len(data) > 1<<20 {
		return false
	}
	out := OutputID(sha256.Sum256(data))
	resc := make(chan *cacheprog.Response, 1)
	c.forgePuts.Add(1)
	if c.writeToChild(&cacheprog.Request{
		Command:  cacheprog.CmdPut,
		ActionID: a[:],
		OutputID: out[:],
		Body:     bytes.NewReader(data),
		BodySize: int64(len(data)),
	}, resc) != nil {
		c.forgePuts.Done()
		return false
	}
	go func() {
		defer c.forgePuts.Done()
		if res := <-resc; res != nil && res.Err == "" && res.DiskPath != "" {
			c.noteOutputFile(out, res.DiskPath)
		}
	}()
	return true
}
