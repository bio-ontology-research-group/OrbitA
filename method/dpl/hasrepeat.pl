nn(mnist_net,[X],Y,[0,1,2,3,4,5,6,7,8,9]) :: digit(X,Y).

same(X,Y) :- digit(X,D), digit(Y,D).

has_repeat(A,B,C) :- same(A,B).
has_repeat(A,B,C) :- same(A,C).
has_repeat(A,B,C) :- same(B,C).
