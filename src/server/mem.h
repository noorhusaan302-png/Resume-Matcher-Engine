// mem.h - hand memory that was freed back to the operating system.
//
// free() gives memory back to the C library, not to the system: a process that built a
// large thing and let it go keeps that much resident. On a host that counts resident
// memory against a limit, that is memory lost. After work that frees a lot at once
// (loading the saved jobs, finishing a batch of uploads) this asks the library to
// return what it is not using. It costs a few milliseconds and changes no data.
#pragma once
#ifdef __GLIBC__
#include <malloc.h>
inline void give_back_memory() { malloc_trim(0); }
#else
inline void give_back_memory() {}
#endif
