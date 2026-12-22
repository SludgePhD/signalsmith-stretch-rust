use std::{
    alloc::{GlobalAlloc, Layout},
    backtrace::Backtrace,
    cell::Cell,
    hint::black_box,
    thread,
};

struct Violation {
    kind: ViolationKind,
    layout: Layout,
    backtrace: Backtrace,
}

impl Violation {
    fn new(kind: ViolationKind, layout: Layout) -> Self {
        Self {
            kind,
            layout,
            backtrace: Backtrace::force_capture(),
        }
    }
}

#[derive(Clone, Copy)]
enum ViolationKind {
    Alloc,
    Dealloc,
}

thread_local! {
    static ALLOC_FORBID_COUNT: Cell<usize> = const { Cell::new(0) };
    static FIRST_VIOLATION: Cell<Option<Violation>> = const { Cell::new(None) };
}

fn record_violation(kind: ViolationKind, layout: Layout) {
    // Allow allocations, since the backtrace infra needs that.
    let old_count = ALLOC_FORBID_COUNT.replace(0);

    match FIRST_VIOLATION.take() {
        None => FIRST_VIOLATION.set(Some(Violation::new(kind, layout))),
        prev @ Some(_) => FIRST_VIOLATION.set(prev),
    }

    ALLOC_FORBID_COUNT.set(old_count);
}

struct TestAlloc;

#[allow(unsafe_code)]
unsafe impl GlobalAlloc for TestAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if ALLOC_FORBID_COUNT.get() != 0 {
            record_violation(ViolationKind::Alloc, layout);
        }

        std::alloc::System.alloc(layout)
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        if ALLOC_FORBID_COUNT.get() != 0 {
            record_violation(ViolationKind::Dealloc, layout);
        }

        std::alloc::System.dealloc(ptr, layout);
    }
}

#[global_allocator]
static ALLOC: TestAlloc = TestAlloc;

pub fn assert_no_alloc<F, R>(f: F) -> R
where
    F: FnOnce() -> R,
{
    let prev_violation = FIRST_VIOLATION.take();
    ALLOC_FORBID_COUNT.set(ALLOC_FORBID_COUNT.get() + 1);

    struct Guard {
        viol: Option<Violation>,
    }
    impl Drop for Guard {
        fn drop(&mut self) {
            ALLOC_FORBID_COUNT.set(ALLOC_FORBID_COUNT.get() - 1);
            FIRST_VIOLATION.set(self.viol.take());
        }
    }

    let guard = Guard {
        viol: prev_violation,
    };
    let result = f();
    let violation = FIRST_VIOLATION.take();
    drop(guard);

    if let Some(violation) = violation {
        // If we get here, `f` did not unwind, and there was a forbidden (de-)allocation.
        // We don't care about (de-)allocations made as a consequence of an assertion failure or
        // other kind of panic that propagates all the way out of this function, since the panic
        // carries more useful error information and will terminate the thread regardless.

        let current = thread::current();
        let thread = current.name().unwrap_or("<unnamed>");
        let what = match violation.kind {
            ViolationKind::Alloc => "allocate",
            ViolationKind::Dealloc => "deallocate",
        };
        let bytes = violation.layout.size();
        panic!(
            "thread '{thread}' attempted to {what} {bytes} bytes at:\n{}",
            violation.backtrace
        );
    }

    result
}

#[test]
fn test_not_forbidden() {
    black_box(Vec::<u8>::with_capacity(12));
}

#[test]
#[should_panic(expected = "attempted to allocate 12 bytes")]
fn test_alloc() {
    assert_no_alloc(|| {
        black_box(Vec::<u8>::with_capacity(12));
    });
}

#[test]
#[should_panic(expected = "attempted to deallocate 12 bytes")]
fn test_dealloc() {
    let vec = black_box(Vec::<u8>::with_capacity(12));
    assert_no_alloc(|| {
        drop(vec);
    });
}

/// Panics typically perform allocations, but should be forwarded instead of getting replaced by
/// panics relating to the allocation.
#[test]
#[should_panic(expected = "test panic! 42")]
fn test_panic() {
    let i = black_box(42);
    assert_no_alloc(|| panic!("test panic! {i}"));
}
