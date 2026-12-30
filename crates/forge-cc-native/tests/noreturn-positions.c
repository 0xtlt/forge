/* Where `noreturn` is about the declared function: `ends_` in its name says so.
   The unit test reads the names. */
#define DEAD __attribute__((noreturn))
typedef void function(int);
typedef void (*pointer)(int);

DEAD void ends_specifier(int);
void DEAD ends_late_specifier(int);
__attribute__((cold, __noreturn__)) void ends_list(int);
_Noreturn void ends_keyword(int);
void _Noreturn ends_late_keyword(int);
void ends_trailing(int) DEAD;
void ends_redeclared(int);
void ends_redeclared(int) DEAD;
DEAD function ends_function_type;
function ends_trailing_function_type DEAD;
DEAD void *ends_pointer_result(int);
void *ends_trailing_pointer_result(int) DEAD;
DEAD void (*ends_specifier_result(int))(int);
_Noreturn void (*ends_keyword_result(int))(int);
void (*ends_trailing_result(int))(int) DEAD;
DEAD pointer ends_typedef_result(int);
DEAD void (DEAD *ends_both(int))(int);
void returns_first(int), DEAD ends_second(int);
void ends_first(int) DEAD, returns_second(int);

/* About the function that the result points to. */
void (DEAD *returns_nested(int))(int);
void (* DEAD returns_after_star(int))(int);
void (* const DEAD returns_after_qualifier(int))(int);
void (DEAD * const returns_before_qualifier(int))(int);
void (DEAD **returns_two_stars(int))(int);
void (* DEAD *returns_between_stars(int))(int);
void (** DEAD returns_after_two_stars(int))(int);
void (DEAD (*returns_parentheses(int)))(int);
void (*(DEAD returns_inner_parentheses(int)))(int);
void (DEAD *(*returns_deep(int))(int))(int);
void (*(DEAD *returns_middle(int))(int))(int);
void (DEAD *(*returns_array(int))[2])(int);
extern void (DEAD *returns_typedef(int))(int);
function *returns_typedef(int);
void (DEAD *ends_nested_then_trailing(int))(int) DEAD;
void (DEAD *returns_dead_pointer(int))(int), (*returns_after_it(int))(int);

/* About a parameter, or the type behind a typedef. */
void returns_parameter(void (DEAD *callback)(int));
void returns_trailing_parameter(void (*callback)(int) DEAD);
void returns_abstract_parameter(void (DEAD *)(int));
typedef void (DEAD *dead_pointer)(int);
dead_pointer returns_typedef_result(int);
__typeof__(void (DEAD *)(int)) returns_typeof_result(int);
