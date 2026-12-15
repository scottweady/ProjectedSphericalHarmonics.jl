# To do list — ProjectedSphericalHarmonics.jl

# Create AbstractTriangular array operator
    - Concrete data types should generalize operators that act per frequency, and operators that shift frequencies
    - It should save the coefficient per action
    - Per frequency operators will save the banded matrix. This should have an option to include aliasing or not
    - Shift operators save the rectangular matrices and how many frequencies it moves
    - Probably I need an operator is able to save the sum of this operators

# Specialize Disk type
    - Breaking change for many functions. Proceed with caution
    - Disk type should save enough information to do the psh/ipsh transform and some information of the discretization
    - Right now it saves too much information for stuff that should be in their own operators
    - It should have a flag to use custom spherical transforms


# Solver
    - This should be a data type that saves what kind of solver is gonna be used for our problem
    - For elliptic problems it should be aware of the full triangular operator, how it acts on the harmonic function and the boundary data
    - Per frequency direct solver, it should contain the almost banded matrices. Have a flag on creation to decide if it saves the matrix of the linear system or the QR decomposition of this matrices.
    - Option for GMRES solver
    - For advection difusion we have a block triangular system