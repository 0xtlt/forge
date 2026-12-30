int printf(const char *, ...);

int write_message(const char *text, int ch) {
    printf("%s\n", text);
    printf("%c", ch);
    printf("\r");
    return printf("%s\n", text);
}
