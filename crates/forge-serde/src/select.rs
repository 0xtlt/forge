//! Internal selection shared by the configuration readers. The ordinary
//! reader uses a zero-sized selector so it has no path state or key probes.
use crate::{Data, Segment, Value};

pub trait Select: Copy {
    const ALL: Self;

    fn child(self, step: Segment<'_>) -> Self;
    fn keep(self) -> bool;
    fn complete(self) -> bool;

    // Anchors have to be recorded in full, even outside the requested
    // branch. Narrow the copy used by the document after recording it.
    fn narrow(self, value: &mut Value<'_>);
}

impl Select for () {
    const ALL: Self = ();
    #[inline]
    fn child(self, _: Segment<'_>) -> Self {}
    #[inline]
    fn keep(self) -> bool {
        true
    }
    #[inline]
    fn complete(self) -> bool {
        true
    }
    #[inline]
    fn narrow(self, _: &mut Value<'_>) {}
}

impl Select for Option<&[Segment<'_>]> {
    const ALL: Self = Some(&[]);

    fn child(self, step: Segment<'_>) -> Self {
        match self? {
            [] => Self::ALL,
            [head, tail @ ..] if *head == step => Some(tail),
            _ => None,
        }
    }

    fn keep(self) -> bool {
        self.is_some()
    }

    fn complete(self) -> bool {
        matches!(self, Some([]))
    }

    fn narrow(self, mut value: &mut Value<'_>) {
        let Some(path) = self else { return };
        for step in path {
            value = match (&mut value.data, step) {
                (Data::Map(fields), Segment::Key(key)) => {
                    fields.retain(|(k, _)| k == key);
                    let Some((_, child)) = fields.first_mut() else {
                        return;
                    };
                    child
                }
                (Data::Seq(items), Segment::Index(i)) => {
                    if *i >= items.len() {
                        items.clear();
                        return;
                    }
                    items.swap(0, *i);
                    items.truncate(1);
                    &mut items[0]
                }
                _ => return,
            };
        }
    }
}

// Along the requested path each collection retains at most one child.
// Index matching happened while parsing, before siblings were discarded.
pub fn selected<'de>(mut value: Value<'de>, path: &[Segment<'_>]) -> Option<Value<'de>> {
    for step in path {
        value = match (value.data, step) {
            (Data::Map(fields), Segment::Key(k)) => fields.into_iter().find(|(key, _)| key == k)?.1,
            (Data::Seq(items), Segment::Index(_)) => items.into_iter().next()?,
            _ => return None,
        };
    }
    Some(value)
}
