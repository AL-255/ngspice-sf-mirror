

#if defined(__MINGW32__) || defined(_MSC_VER)
#include <windows.h>
#endif

#include "ngspice/ngspice.h"
#include "ngspice/cpdefs.h"
#include "ngspice/dvec.h"
#include "control.h"

#if NGSPICE_OPT_GENERAL && !defined(SHARED_MODULE)
#define NG_DVEC_POOL_CAP 512
static struct dvec *ng_dvec_pool[NG_DVEC_POOL_CAP];
static int ng_dvec_pool_cnt = 0;

/* 4 exact-capacity TMALLOC double-buffer pools: 8, 64, 256, 512 doubles + 64B name pool */
static void *ng_dbuf_pool_8[NG_DVEC_POOL_CAP];
static int   ng_dbuf_cnt_8 = 0;
static void *ng_dbuf_pool_64[NG_DVEC_POOL_CAP];
static int   ng_dbuf_cnt_64 = 0;
static void *ng_dbuf_pool_256[NG_DVEC_POOL_CAP];
static int   ng_dbuf_cnt_256 = 0;
static void *ng_dbuf_pool_512[NG_DVEC_POOL_CAP];
static int   ng_dbuf_cnt_512 = 0;
static char *ng_namebuf_pool[1024];
static int   ng_namebuf_cnt = 0;

static inline void *
ng_dbuf_pop(int * inout_doubles)
{
    int nd = *inout_doubles;
    if (nd <= 8) {
        *inout_doubles = 8;
        if (ng_dbuf_cnt_8 > 0)
            return ng_dbuf_pool_8[--ng_dbuf_cnt_8];
        return TMALLOC(double, 8);
    }
    if (nd <= 64) {
        *inout_doubles = 64;
        if (ng_dbuf_cnt_64 > 0)
            return ng_dbuf_pool_64[--ng_dbuf_cnt_64];
        return TMALLOC(double, 64);
    }
    if (nd <= 256) {
        *inout_doubles = 256;
        if (ng_dbuf_cnt_256 > 0)
            return ng_dbuf_pool_256[--ng_dbuf_cnt_256];
        return TMALLOC(double, 256);
    }
    if (nd <= 512) {
        *inout_doubles = 512;
        if (ng_dbuf_cnt_512 > 0)
            return ng_dbuf_pool_512[--ng_dbuf_cnt_512];
        return TMALLOC(double, 512);
    }
    return NULL;
}

static inline int
ng_dbuf_try_push(void *ptr, int alloc_doubles)
{
    if (!ptr)
        return 0;
    if (alloc_doubles == 8 && ng_dbuf_cnt_8 < NG_DVEC_POOL_CAP) {
        ng_dbuf_pool_8[ng_dbuf_cnt_8++] = ptr;
        return 1;
    }
    if (alloc_doubles == 64 && ng_dbuf_cnt_64 < NG_DVEC_POOL_CAP) {
        ng_dbuf_pool_64[ng_dbuf_cnt_64++] = ptr;
        return 1;
    }
    if (alloc_doubles == 256 && ng_dbuf_cnt_256 < NG_DVEC_POOL_CAP) {
        ng_dbuf_pool_256[ng_dbuf_cnt_256++] = ptr;
        return 1;
    }
    if (alloc_doubles == 512 && ng_dbuf_cnt_512 < NG_DVEC_POOL_CAP) {
        ng_dbuf_pool_512[ng_dbuf_cnt_512++] = ptr;
        return 1;
    }
    return 0;
}
#endif

#if defined SHARED_MODULE

/*Use Windows threads if on W32 without pthreads*/
#ifndef HAVE_LIBPTHREAD

#if defined(__MINGW32__) || defined(_MSC_VER)
//#if defined(_MSC_VER)
#ifdef SRW
#define mutex_lock(a) AcquireSRWLockExclusive(a)
#define mutex_unlock(a) ReleaseSRWLockExclusive(a)
typedef SRWLOCK mutexType;
#else
#define mutex_lock(a) EnterCriticalSection(a)
#define mutex_unlock(a) LeaveCriticalSection(a)
typedef CRITICAL_SECTION mutexType;
#endif
#define thread_self() GetCurrentThread()
#define threadid_self() GetCurrentThreadId()
typedef HANDLE threadId_t;
#define WIN_THREADS
#define THREADS

#endif

#else

#include <pthread.h>
#define mutex_lock(a) pthread_mutex_lock(a)
#define mutex_unlock(a) pthread_mutex_unlock(a)
#define thread_self() pthread_self()
#define threadid_self() 0  //FIXME t.b.d.
typedef pthread_mutex_t mutexType;
typedef pthread_t threadId_t;
#define THREADS
static pthread_cond_t cond = PTHREAD_COND_INITIALIZER;
static bool cont_condition;

#endif

extern mutexType vecreallocMutex;

#endif

struct dvec *dvec_alloc(/* NOT const -- assigned to char */ char *name,
        int type, short flags, int length, void *storage)
{
#if NGSPICE_OPT_GENERAL && !defined(SHARED_MODULE)
    struct dvec * const rv = (ng_dvec_pool_cnt > 0)
        ? ng_dvec_pool[--ng_dvec_pool_cnt]
        : TMALLOC(struct dvec, 1);
#else
    struct dvec * const rv = TMALLOC(struct dvec, 1);
#endif

    /* If the allocation failed, return NULL as a failure flag.
     * As of 2019-03, TMALLOC will not return on failure, so this check is
     * redundant, but it may be useful if it is decided to allow the
     * allocation functions to return NULL on failure and handle recovery
     * by the calling functions */
    if (!rv) {
        return NULL;
    }

    /* Set all fields to 0 */
    ZERO(rv, struct dvec);
#if NGSPICE_OPT_GENERAL
    if (ng_fe_tracked_dvec_cnt > 0)
        ng_fe_obj_unregister_dvec(rv);
#endif

    /* Set information on the vector from parameters. Note that storage for
     * the name string belongs to the dvec when this function returns. */
    rv->v_name = name;
    rv->v_type = type;
    rv->v_flags = (short)(flags & ~VF_POOLED_NAME);
    rv->v_length = length;
    rv->v_alloc_length = length;
    rv->v_numdims = 1; /* Assume 1 D */
    rv->v_dims[0] = length;

    if (length == 0) { /* Redundant due to ZERO() call above */
        rv->v_realdata = NULL;
        rv->v_compdata = NULL;
    }
    else if (flags & VF_REAL) {
        /* Vector consists of real data. Use the supplied storage if given
         * or allocate if not */
        rv->v_realdata = storage
            ? (double *) storage
            : TMALLOC(double, length);
        rv->v_compdata = NULL;
    }
    else if (flags & VF_COMPLEX) {
        /* Vector holds complex data. Perform actions as for real data */
        rv->v_realdata = NULL;
        rv->v_compdata = storage
            ? (ngcomplex_t *) storage
            : TMALLOC(ngcomplex_t, length);
    }

    /* Set remaining fields to none/unknown. Again not required due to
     * the ZERO() call */
    rv->v_plot = NULL;
    rv->v_scale = NULL;

    return rv;
} /* end of function dvec_alloc */

struct dvec *
dvec_alloc_pooled_name(const char *src_name, int type, short flags)
{
    if (!src_name)
        return dvec_alloc(NULL, type, flags, 0, NULL);
#if NGSPICE_OPT_GENERAL && !defined(SHARED_MODULE)
    size_t len = strlen(src_name);
    if (len < 64) {
        char *nb = (ng_namebuf_cnt > 0)
            ? ng_namebuf_pool[--ng_namebuf_cnt]
            : TMALLOC(char, 64);
        memcpy(nb, src_name, len + 1);
        struct dvec *rv = dvec_alloc(nb, type, flags, 0, NULL);
        if (rv)
            rv->v_flags |= VF_POOLED_NAME;
        return rv;
    }
#endif
    return dvec_alloc(copy(src_name), type, flags, 0, NULL);
}


/* Resize dvec to length if storage is NULL or replace
 * its existing allocation with storage if not
 */
void dvec_realloc(struct dvec *v, int length, void *storage)
{
    if (isreal(v)) {
        if (storage) {
            tfree(v->v_realdata);
            v->v_realdata = (double *) storage;
        }
        else {
            v->v_realdata = TREALLOC(double, v->v_realdata, length);
        }
    }
    else {
        if (storage) {
            tfree(v->v_compdata);
            v->v_compdata = (ngcomplex_t *) storage;
        }
        else {
            v->v_compdata = TREALLOC(ngcomplex_t, v->v_compdata, length);
        }
    }

    v->v_length = length;
    v->v_alloc_length = length;
#if NGSPICE_OPT_GENERAL
    if (ng_fe_tracked_dvec_cnt > 0)
        ng_fe_obj_unregister_dvec(v);
#endif
} /* end of function dvec_realloc */

/* called from plotAddReal(Complex)Value, to increase
   storage for result vectors.
   In shared ngspice this may be locked, e.g. during plotting in the primary
   thread, while the simulation is running in the background thread. Locking and unlocking 
   is done by API functions ngSpice_LockRealloc(), ngSpice_UnlockRealloc(). */
void dvec_extend(struct dvec *v, int length)
{
#if defined SHARED_MODULE
    mutex_lock(&vecreallocMutex);
#endif
#if NGSPICE_OPT_GENERAL && !defined(SHARED_MODULE)
    if (v->v_alloc_length == 0 && length > 0) {
        if (isreal(v) && v->v_realdata == NULL && length <= 512) {
            int nd = length;
            void *p = ng_dbuf_pop(&nd);
            if (p) {
                v->v_realdata = (double *)p;
                v->v_alloc_length = nd;
                return;
            }
        } else if (!isreal(v) && v->v_compdata == NULL && length <= 256) {
            int nd = length * 2;
            void *p = ng_dbuf_pop(&nd);
            if (p) {
                v->v_compdata = (ngcomplex_t *)p;
                v->v_alloc_length = nd / 2;
                return;
            }
        }
    }
#endif
    if (isreal(v)) {
        v->v_realdata = TREALLOC(double, v->v_realdata, length);
    }
    else {
        v->v_compdata = TREALLOC(ngcomplex_t, v->v_compdata, length);
    }
    v->v_alloc_length = length;
#if defined SHARED_MODULE
    mutex_unlock(&vecreallocMutex);
#endif
} /* end of function dvec_extend */



void dvec_trunc(struct dvec *v, int length)
{
    /* Ensure valid */
    if (v->v_alloc_length <= length) {
        v->v_length = length;
    }
} /* end of function dvec_trunc */



void dvec_free(struct dvec *v)
{
    /* Check for freed vector */
    if (v == (struct dvec *) NULL) {
        return;
    }
#if NGSPICE_OPT_GENERAL
    ng_fe_obj_unregister_dvec(v);
#endif

    /* Free the various allocations */
    if (v->v_name) {
#if NGSPICE_OPT_GENERAL && !defined(SHARED_MODULE)
        if ((v->v_flags & VF_POOLED_NAME) && ng_namebuf_cnt < 1024) {
            ng_namebuf_pool[ng_namebuf_cnt++] = v->v_name;
            v->v_name = NULL;
        } else
#endif
        {
            txfree(v->v_name);
        }
    }
#if NGSPICE_OPT_GENERAL && !defined(SHARED_MODULE)
    if (v->v_realdata) {
        if (!ng_dbuf_try_push(v->v_realdata, v->v_alloc_length))
            txfree(v->v_realdata);
        v->v_realdata = NULL;
    }
    else if (v->v_compdata) {
        if (!ng_dbuf_try_push(v->v_compdata, v->v_alloc_length * 2))
            txfree(v->v_compdata);
        v->v_compdata = NULL;
    }
    if (ng_dvec_pool_cnt < NG_DVEC_POOL_CAP) {
        ng_dvec_pool[ng_dvec_pool_cnt++] = v;
        return;
    }
    txfree(v);
#else
    if (v->v_realdata) {
        txfree(v->v_realdata);
    }
    else if (v->v_compdata) { /* if data real, not complex */
        txfree(v->v_compdata);
    }
    txfree(v);
#endif
} /* end of function dvec_free */



