#include <stdio.h>
#include <stddef.h>
static int choose(int *p) {return p ? *p : -1;}
int main(void) {
    const unsigned i=0b1010'0110u;
    typeof_unqual(i) n=i;
    n+=1;
    void *p=nullptr;
    auto count=n+1u;
    static_assert(sizeof(count)==sizeof(unsigned));
    nullptr_t empty=nullptr;
    auto pointer=empty;
    static_assert(_Generic(pointer, nullptr_t:1, void *:0));
    int value=19;
    auto address=&value;
    auto next=(*address)++;
    static_assert(_Generic(next,int:1,default:0));
    printf("%d %u %u %zu %d %d %d %d\n",p==nullptr,n,count,sizeof(nullptr),
           choose(pointer),choose(address),next,choose(value==20?nullptr:&value));
    return 0;
}
